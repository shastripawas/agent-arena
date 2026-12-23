"""T4.9: a run killed mid-way and resumed gives the same metrics file as an uninterrupted run."""

import json
from dataclasses import replace

import pytest

from fagent.rollout.runner import RolloutConfig
from fagent.train.grpo import GrpoSetup, train
from fagent.utils.config import RewardConfig, load_prompt, load_train

TIMING = {"rollout_s", "update_s"}


class Killed(Exception):
    pass


def _force_some_commands(model, tok):
    """Test double: the tiny random model never writes a COMMAND: line, so every return would be equal
    and nothing would train. Overwrite the first two reply tokens with "COMMAND: north" in about half
    the rows, chosen with torch's global RNG (which checkpoints restore, so runs stay comparable)."""
    import torch

    cmd, north = tok.convert_tokens_to_ids(["COMMAND:", "north"])
    real_generate = model.generate

    def generate(input_ids, **kw):
        seqs = real_generate(input_ids, **kw)
        p = input_ids.shape[1]
        force = torch.rand(seqs.shape[0]) < 0.5
        if seqs.shape[1] >= p + 2:
            seqs[force, p], seqs[force, p + 1] = cmd, north
        return seqs

    model.generate = generate


def _setup(tiny_cfg, games, val):
    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer

    import torch

    torch.manual_seed(tiny_cfg.seed)  # LoRA's A matrices are drawn from the global RNG: same start every setup
    model, tok = load_model_and_tokenizer(tiny_cfg)
    model = attach_lora(model, tiny_cfg)
    _force_some_commands(model, tok)
    count = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    # Off-list commands are not penalised here, so "COMMAND: <anything>" vs no command gives the
    # tiny random model differing returns, hence non-zero advantages and real updates.
    reward = RewardConfig(invalid_penalty=0.02, penalise_offlist=False)
    roll = RolloutConfig(prompt=load_prompt(), max_turns=3, level=1, count_tokens=count, reward=reward)
    return GrpoSetup(
        model=model, tokenizer=tok, policy=LLMPolicy(model, tok, tiny_cfg), train_games=games, val_games=val,
        train_rollout=roll, val_rollout=replace(roll, max_turns=4), env_max_steps=50, val_max_new_tokens=6,
    )


def _cfg():
    return replace(
        load_train(), games_per_step=2, group_size=4, max_new_tokens=8, gen_batch=5, micro_batch_tokens=4000,
        minibatches=2, total_batches=5, val_every=2, val_games=1, checkpoint_every=2, checkpoint_minutes=1e5,
        lr=5e-2,
    )


def _rows(run_dir):
    rows = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


@pytest.mark.cpu
def test_resume_mid_run(tiny_cfg, level1, game_cache, tmp_path, capsys):
    tr = level1.splits["train"].start
    games = [(s, game_cache(level1, s)) for s in (tr, tr + 1, tr + 2)]
    val = [(level1.splits["val"].start, game_cache(level1, level1.splits["val"].start))]
    cfg = _cfg()

    straight = tmp_path / "straight"
    train(cfg, _setup(tiny_cfg, games, val), straight)
    printed = capsys.readouterr().out
    assert all(f"batch   {b}/5" in printed for b in range(1, 6)) and "VAL batch 2" in printed

    killed = tmp_path / "killed"

    def kill_after_3(b):
        if b == 3:  # batch 3's metrics are written, but the last checkpoint is from batch 2
            raise Killed

    with pytest.raises(Killed):
        train(cfg, _setup(tiny_cfg, games, val), killed, on_batch_end=kill_after_3)
    assert [r["batch"] for r in _rows(killed) if r["kind"] == "train"] == [1, 2, 3]

    out = train(cfg, _setup(tiny_cfg, games, val), killed)  # a fresh process: new model, same run dir
    rows = _rows(killed)
    assert [(r["batch"], r["kind"]) for r in rows] == [
        (1, "train"), (2, "train"), (2, "val"), (3, "train"), (4, "train"), (4, "val"), (5, "train")
    ]
    assert rows == _rows(straight)  # same numbers as never being interrupted
    # the invalid-turn log is cut back on resume too: no duplicated or missing batches
    logs = [(d / "invalid.jsonl").read_text() for d in (killed, straight)]
    assert logs[0] == logs[1] and logs[0]
    assert out["last_batch"] == 5
    meta = json.loads((killed / "ckpt" / "meta.json").read_text())
    assert meta["step"] == 5
    # the run actually trained (otherwise this test would prove little)
    assert sum(r.get("upd_n_updates", 0) for r in rows if r["kind"] == "train") > 0
