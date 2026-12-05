"""T2.1 (real model) and T2.6 (memory headroom): GPU only, real Qwen3.5 model."""

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


def test_memory_headroom(level1, game_cache):
    """T2.6: G rollouts of one level-1 game, then one backward pass over the whole group,
    completes without running out of memory. Prints peak memory for the handoff."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer
    from fagent.model.logprobs import action_logprobs
    from fagent.rollout.runner import RolloutConfig, play_group
    from fagent.utils.config import load_model_config, load_prompt

    cfg = load_model_config()
    if cfg.lora_targets is None:
        pytest.skip("set lora_targets in configs/model.yaml first")
    model, tok = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    policy = LLMPolicy(model, tok, cfg)
    seed = level1.splits["train"].start
    rcfg = RolloutConfig(
        prompt=load_prompt(), max_turns=level1.max_episode_steps, level=1,
        count_tokens=lambda s: len(tok(s).input_ids),
    )

    torch.cuda.reset_peak_memory_stats()
    episodes = play_group(policy, game_cache(level1, seed), cfg.group_size, rcfg, game_seed=seed,
                          max_steps=level1.max_episode_steps)
    rollout_peak = torch.cuda.max_memory_allocated()

    # One backward pass over every turn of the group (gradients accumulate turn by turn).
    model.zero_grad(set_to_none=True)
    n_tokens = 0
    for ep in episodes:
        for t in ep.turns:
            if not t.action_token_ids:
                continue
            prompt_ids = policy.encode_prompt(t.prompt)
            lp = action_logprobs(model, prompt_ids, torch.tensor(t.action_token_ids))
            (-lp.sum()).backward()
            n_tokens += len(t.action_token_ids)
    total_peak = torch.cuda.max_memory_allocated()
    gib = 1024**3
    print(
        f"\nG={cfg.group_size}: {sum(e.num_turns for e in episodes)} turns, {n_tokens} action tokens | "
        f"peak during rollouts {rollout_peak / gib:.2f} GiB, overall {total_peak / gib:.2f} GiB | "
        f"device total {torch.cuda.get_device_properties(0).total_memory / gib:.1f} GiB"
    )
    assert any(p.grad is not None for n, p in model.named_parameters() if "lora_" in n)


def test_base_frozen_real_model():
    """T2.1 (real model): trainable share below 2% with the configured adapter."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from fagent.model.load import attach_lora, load_model_and_tokenizer, trainable_report
    from fagent.utils.config import load_model_config

    cfg = load_model_config()
    if cfg.lora_targets is None:
        pytest.skip("set lora_targets in configs/model.yaml first")
    model, _ = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    r = trainable_report(model)
    print(f"\ntrainable {r['trainable']:,} of {r['total']:,} ({r['percent']:.3f}%)")
    assert 0 < r["percent"] < 2.0
    for name, p in model.named_parameters():
        assert p.requires_grad == ("lora_" in name), name
