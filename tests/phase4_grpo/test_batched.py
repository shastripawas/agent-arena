"""Batched rollouts follow play_episode's rules exactly; batched sampling is order- and padding-safe."""

import hashlib
from dataclasses import replace

import pytest

from fagent.agent.policies import Policy, PolicyOutput
from fagent.rollout.batched import play_groups, sample_replies
from fagent.rollout.runner import RolloutConfig, play_episode
from fagent.envs.textworld_env import TextWorldEnv
from fagent.utils.config import load_prompt, load_reward


class HashPolicy(Policy):
    """Stateless and deterministic: a reply depends only on the prompt and the game step.
    About one turn in three has no command; the rest play the game's own plan (or an off-list command)."""

    name = "hash"

    def act(self, messages, step):
        h = int(hashlib.sha256(repr(messages).encode()).hexdigest(), 16) % 6
        plan = step.info.get("policy_commands") or ["look"]
        if h in (0, 1):
            return PolicyOutput(text="thinking, no command")
        if h == 2:
            return PolicyOutput(text="COMMAND: dance wildly", token_ids=[1, 2], logprobs=[-0.1, -0.2])
        return PolicyOutput(text=f"COMMAND: {plan[0]}", token_ids=[3], logprobs=[-0.3])


@pytest.fixture
def two_games(level1, game_cache):
    start = level1.splits["train"].start
    return [(s, game_cache(level1, s)) for s in (start, start + 1)]


def rcfg(max_turns):
    return RolloutConfig(prompt=load_prompt(), max_turns=max_turns, level=1, reward=load_reward())


@pytest.mark.cpu
def test_play_groups_matches_play_episode(two_games):
    """Same records, field for field, as playing each episode on its own."""
    cfg = rcfg(12)
    groups = play_groups(HashPolicy(), two_games, 2, cfg, max_steps=50)
    assert len(groups) == 2 and all(len(g) == 2 for g in groups)
    for (seed, path), group in zip(two_games, groups):
        for r, ep in enumerate(group):
            env = TextWorldEnv(path, 50)
            try:
                ref = play_episode(HashPolicy(), env, cfg, game_seed=seed, rollout=r)
            finally:
                env.close()
            assert ep.summary_dict() == ref.summary_dict()
            assert [t.to_dict() for t in ep.turns] == [t.to_dict() for t in ref.turns]
    # the scripted mix really exercised invalid turns and at least one win
    turns = [t for g in groups for e in g for t in e.turns]
    assert any(not t.valid for t in turns) and any(e.won for g in groups for e in g)


@pytest.mark.cpu
def test_play_groups_bad_group_size(two_games):
    with pytest.raises(ValueError):
        play_groups(HashPolicy(), two_games, 0, rcfg(5), max_steps=50)


def _prompts():
    return [
        [{"role": "user", "content": "go north"}],
        [{"role": "user", "content": " ".join(["take the key from the chest"] * 6)}],
        [{"role": "system", "content": "look"}, {"role": "user", "content": "open the door ."}],
    ]


@pytest.mark.cpu
def test_sample_replies_padding_and_order(lora_setup, tiny_cfg):
    """Near-greedy sampling: each prompt's reply is the same whether generated alone or in a padded
    batch of 3 (sorted by length internally), so left padding and output order are both right."""
    from fagent.agent.llm_policy import LLMPolicy

    model, tok, _ = lora_setup
    policy = LLMPolicy(model, tok, replace(tiny_cfg, temperature=1e-4))
    batched = sample_replies(policy, _prompts(), gen_batch=3, max_new_tokens=8)
    alone = [sample_replies(policy, [p], gen_batch=1, max_new_tokens=8)[0] for p in _prompts()]
    assert [o.token_ids for o in batched] == [o.token_ids for o in alone]


@pytest.mark.cpu
def test_sample_replies_trimmed(lora_setup):
    model, tok, policy = lora_setup
    outs = sample_replies(policy, _prompts() * 4, gen_batch=5, max_new_tokens=8)
    assert len(outs) == 12
    for o in outs:
        assert 1 <= len(o.token_ids) <= 8
        assert tok.eos_token_id not in o.token_ids[:-1]  # cut right after the first end token
        assert o.text == tok.decode(o.token_ids, skip_special_tokens=True)
        assert o.logprobs == []  # recomputed at update time


@pytest.mark.cpu
def test_play_groups_with_llm(lora_setup, two_games):
    model, tok, policy = lora_setup
    cfg = replace(rcfg(3), count_tokens=lambda s: len(tok(s, add_special_tokens=False).input_ids))
    groups = play_groups(policy, two_games, 3, cfg, max_steps=50, gen_batch=4, max_new_tokens=6)
    eps = [e for g in groups for e in g]
    assert [e.rollout for e in eps] == [0, 1, 2, 0, 1, 2]
    assert all(t.action_token_ids and len(t.action_token_ids) <= 6 for e in eps for t in e.turns)
