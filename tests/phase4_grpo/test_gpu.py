"""Phase 4 on the real model (GPU only): batched scoring agrees with per-turn scoring, and one
real training step fits in memory (T2.6 for the Phase 4 settings). Run on the workstation:

    pytest tests/phase4_grpo/test_gpu.py -m gpu -s                # everything
    pytest tests/phase4_grpo/test_gpu.py -m gpu -s -k level2      # level 2 only (needs its games)
"""

import gc
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


@pytest.fixture
def real_model():
    """Loader for the real model + LoRA: real_model(**config overrides) -> (model, tok, policy, cfg).

    On teardown the weights are dropped from the GPU even if the test failed. pytest keeps a failed
    test's traceback, whose frames still refer to the model, so without this the next test runs out
    of memory. Moving to "meta" frees the storage whoever still holds a reference."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    loaded = []

    def load(**overrides):
        out = _load(**overrides)
        loaded.append(out[0])
        return out

    yield load
    for model in loaded:
        model.zero_grad(set_to_none=True)
        model.to("meta")
    loaded.clear()
    gc.collect()
    torch.cuda.empty_cache()


def _load(**overrides):
    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer
    from fagent.utils.config import load_model_config

    cfg = replace(load_model_config(), **overrides)
    torch.manual_seed(cfg.seed)
    model, tok = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    return model, tok, LLMPolicy(model, tok, cfg), cfg


def _train_games(level):
    from fagent.envs.games import game_paths

    try:
        return game_paths(level, "train", Path("data/games"))
    except FileNotFoundError:
        pytest.skip(f"generate the games first: python scripts/make_games.py --level {level.level}")


def _rollout_cfg(tok, max_turns, level=1):
    from fagent.rollout.runner import RolloutConfig
    from fagent.utils.config import load_prompt, load_reward

    return RolloutConfig(prompt=load_prompt(), max_turns=max_turns, level=level,
                         count_tokens=lambda s: len(tok(s, add_special_tokens=False).input_ids), reward=load_reward())


def _check_scoring(real_model, game, level, n_turns):
    """Batched scoring vs action_logprobs on the 8 longest prompts of 8 short episodes of one game."""
    from fagent.model.logprobs import action_logprobs
    from fagent.rollout.batched import play_groups
    from fagent.train.grpo import TurnItem, score_items

    model, tok, policy, cfg = real_model(dtype="float32")
    with torch.no_grad():
        groups = play_groups(policy, [game], 8, _rollout_cfg(tok, n_turns, level), 50, gen_batch=8, max_new_tokens=96)
        items = [TurnItem(policy.encode_prompt(t.prompt).tolist(), list(t.action_token_ids), 0.0, 0)
                 for e in groups[0] for t in e.turns if t.action_token_ids]
        items = sorted(items, key=lambda it: -len(it.prompt_ids))[:8]
        logp, mask = score_items(model, items, tok.pad_token_id)
        diffs = []
        for k, it in enumerate(items):
            ref = action_logprobs(model, torch.tensor(it.prompt_ids), torch.tensor(it.action_ids))
            diffs.append((logp[k, mask[k]].float().cpu() - ref.float().cpu()).abs())
    d = torch.cat(diffs)
    lengths = [len(it.prompt_ids) for it in items]
    print(f"\nlevel {level}: batched vs per-turn log-probs over {d.numel()} tokens, prompts of {min(lengths)}-{max(lengths)} "
          f"tokens: mean |diff| {d.mean():.2e}, max {d.max():.2e}, ratio exp(max) {d.max().exp():.4f}")
    assert d.mean() < 1e-2 and d.max() < 0.1


def test_batched_scoring_matches_per_turn(level1, game_cache, real_model):
    """Left-padded batch scoring (score_items) equals unpadded action_logprobs on real rollouts.
    This checks left padding through Qwen3.5's linear-attention layers. Prints the differences.

    Runs in float32: in bf16, rounding alone gives mean ~2e-2 and max ~3e-1, with or without padding
    (measured 2026-12-23), which would hide a real padding bug. In float32 it is ~7e-4 and ~2e-2."""
    seed = level1.splits["train"].start
    _check_scoring(real_model, (seed, game_cache(level1, seed)), 1, 3)


def test_level2_batched_scoring(real_model):
    """The same check on a level-2 game, 12 turns in, where prompts are longer."""
    from fagent.utils.config import load_level

    _check_scoring(real_model, _train_games(load_level(2))[0], 2, 12)


def _check_memory(real_model, level, max_turns):
    from fagent.train.grpo import GrpoSetup, games_for_batch, train_step
    from fagent.utils.config import load_train

    train_games = _train_games(level)
    model, tok, policy, cfg = real_model()
    tcfg = replace(load_train(), games_per_step=8, minibatches=2, max_turns=max_turns)
    setup = GrpoSetup(model=model, tokenizer=tok, policy=policy, train_games=train_games, val_games=[],
                      train_rollout=_rollout_cfg(tok, max_turns, level.level), val_rollout=_rollout_cfg(tok, 50, level.level),
                      env_max_steps=50, val_max_new_tokens=cfg.max_new_tokens)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tcfg.lr)
    torch.cuda.reset_peak_memory_stats()
    row = train_step(setup, opt, games_for_batch(train_games, 8, tcfg.seed, 1), tcfg)
    gib = 1024**3
    print(f"\nlevel {level.level}, {max_turns}-turn cap: peak {torch.cuda.max_memory_allocated() / gib:.2f} GiB of "
          f"{torch.cuda.get_device_properties(0).total_memory / gib:.1f} | rollout {row['rollout_s']} s, "
          f"update {row['update_s']} s | {row['n_items']} turns trained | first ratio {row.get('upd_first_ratio_mean')}")
    print({k: v for k, v in row.items() if not isinstance(v, (list, dict))})
    if row["upd_n_updates"]:
        assert abs(row["upd_first_ratio_mean"] - 1.0) < 1e-3


def test_train_step_memory(level1, real_model):
    """T2.6 at the Phase 4 settings: one train_step with 8 games x G 8 (= one generate batch of 64)
    at the 30-turn cap, micro-batches of 3.5k tokens. Prints peak memory and timings for the handoff."""
    _check_memory(real_model, level1, 30)


@pytest.mark.parametrize("max_turns", [30, 50])
def test_level2_train_step_memory(real_model, max_turns):
    """The same training step on level-2 games, at the two turn caps under consideration."""
    from fagent.utils.config import load_level

    _check_memory(real_model, load_level(2), max_turns)
