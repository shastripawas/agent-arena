"""T1.6, T1.7 and the runner / policy contracts, on real level-1 games."""

import pytest

from fagent.agent.policies import Policy, PolicyOutput, RandomPolicy, WalkthroughPolicy
from fagent.agent.parser import parse_command
from fagent.envs.textworld_env import TextWorldEnv
from fagent.rollout.runner import RolloutConfig, play_episode, play_group
from fagent.utils.config import load_prompt

from ..conftest import close_quietly


class ScriptedPolicy(Policy):
    """Returns the given outputs in order, then repeats the last one."""

    name = "scripted"

    def __init__(self, outputs):
        self.outputs, self.i = list(outputs), 0

    def reset(self):
        self.i = 0

    def act(self, messages, step):
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return PolicyOutput(text=out, token_ids=[7, 8], logprobs=[-0.5, -0.25])


class WasteFirstTurn(Policy):
    """Wraps a policy; its first output each episode has no command."""

    def __init__(self, inner):
        self.inner, self.first = inner, True
        self.name = inner.name

    def reset(self):
        self.first = True
        self.inner.reset()

    def act(self, messages, step):
        if self.first:
            self.first = False
            return PolicyOutput(text="hmm, let me think about this")
        return self.inner.act(messages, step)


@pytest.fixture
def rcfg(level1):
    return RolloutConfig(prompt=load_prompt(), max_turns=level1.max_episode_steps, level=1)


@pytest.fixture
def game(level1, game_cache):
    seed = level1.splits["train"].start
    return seed, game_cache(level1, seed)


def _play(policy, game, cfg, max_steps=50):
    seed, path = game
    env = TextWorldEnv(path, max_steps)
    try:
        return play_episode(policy, env, cfg, game_seed=seed)
    finally:
        close_quietly(env)


@pytest.mark.cpu
def test_walkthrough_policy_wins_one(game, rcfg):
    ep = _play(WalkthroughPolicy(), game, rcfg)
    assert ep.won and not ep.lost
    assert ep.final_score == ep.max_score
    assert ep.invalid_turns == 0
    assert ep.turns[-1].done is True
    assert all(not t.done for t in ep.turns[:-1])


@pytest.mark.cpu
def test_walkthrough_recovers_after_wasted_turn(game, rcfg):
    ep = _play(WasteFirstTurn(WalkthroughPolicy()), game, rcfg)
    assert ep.turns[0].valid is False
    assert ep.won


@pytest.mark.cpu
def test_walkthrough_recovers_after_no_op_command(game, rcfg):
    """A valid command that changes nothing ("look") must not make it lose its place."""
    class LookFirst(WasteFirstTurn):
        def act(self, messages, step):
            if self.first:
                self.first = False
                return PolicyOutput(text="COMMAND: look")
            return self.inner.act(messages, step)

    ep = _play(LookFirst(WalkthroughPolicy()), game, rcfg)
    assert ep.turns[0].valid is True and ep.turns[0].command == "look"
    assert ep.won


@pytest.mark.slow
def test_walkthrough_policy_wins(level1, game_cache, rcfg):
    """T1.6: WalkthroughPolicy wins 20 of 20 games through the full loop."""
    start = level1.splits["train"].start
    seeds = [s for s in range(start, start + 21) if s not in level1.exclude_seeds][:20]
    lost = [s for s in seeds if not _play(WalkthroughPolicy(), (s, game_cache(level1, s)), rcfg).won]
    assert not lost, f"walkthrough lost on {lost}"


@pytest.mark.cpu
def test_invalid_counts_as_turn(game, rcfg):
    """T1.7: an unparseable output uses a turn, is logged invalid, and the episode continues."""
    ep = _play(ScriptedPolicy(["no command at all", "COMMAND: look"]), game, rcfg)
    t0, t1 = ep.turns[0], ep.turns[1]
    assert t0.valid is False and t0.command is None
    assert t0.observation == rcfg.prompt.invalid_feedback
    assert t0.score == 0 and t0.done is False
    assert t1.valid is True and t1.command == "look"
    assert t1.observation != rcfg.prompt.invalid_feedback
    # The next prompt shows the feedback as the newest observation and the label in history.
    assert rcfg.prompt.invalid_feedback in t1.prompt[1]["content"]
    assert rcfg.prompt.invalid_command_label in t1.prompt[1]["content"]
    assert ep.invalid_turns == 1


@pytest.mark.cpu
def test_turn_cap_counts_invalid(game, level1):
    """All outputs invalid: the episode stops at max_turns, last turn done, nothing won."""
    cfg = RolloutConfig(prompt=load_prompt(), max_turns=3, level=1)
    ep = _play(ScriptedPolicy(["nothing"]), game, cfg)
    assert ep.num_turns == 3 == len(ep.turns)
    assert ep.invalid_turns == 3
    assert [t.done for t in ep.turns] == [False, False, True]
    assert not ep.won


@pytest.mark.cpu
def test_turn_records_complete(game, rcfg):
    ep = _play(ScriptedPolicy(["COMMAND: look", "COMMAND: inventory"]), game, rcfg)
    seed = game[0]
    assert ep.episode_id == f"L1_s{seed}_r0" and ep.policy == "scripted"
    assert ep.game_seed == seed and ep.level == 1 and ep.rollout == 0
    assert ep.num_turns == len(ep.turns) == rcfg.max_turns
    assert ep.total_reward is None
    for i, t in enumerate(ep.turns):
        assert t.turn == i and t.episode_id == ep.episode_id
        assert t.prompt[0]["role"] == "system" and t.prompt[1]["role"] == "user"
        assert t.model_output in ("COMMAND: look", "COMMAND: inventory")
        assert t.command == parse_command(t.model_output)
        assert t.action_token_ids == [7, 8] and t.old_logprobs == [-0.5, -0.25]
        assert t.reward is None and t.max_score == ep.max_score
    # History grows in the prompt: the first command appears in the second prompt.
    assert "> look" in ep.turns[1].prompt[1]["content"]


@pytest.mark.cpu
def test_random_policy_valid(game, rcfg):
    seed, path = game
    env = TextWorldEnv(path, 50)
    try:
        step = env.reset()
        out = RandomPolicy(seed=0).act([], step)
        assert parse_command(out.text) in step.info["admissible_commands"]
        assert out.token_ids == [] and out.logprobs == []
    finally:
        close_quietly(env)


@pytest.mark.cpu
def test_random_policy_seeded(game, rcfg):
    cfg = RolloutConfig(prompt=rcfg.prompt, max_turns=8, level=1)
    a = _play(RandomPolicy(seed=3), game, cfg)
    b = _play(RandomPolicy(seed=3), game, cfg)
    assert [t.command for t in a.turns] == [t.command for t in b.turns]


@pytest.mark.cpu
def test_group_indices(game, rcfg):
    seed, path = game
    eps = play_group(WalkthroughPolicy(), path, 2, rcfg, game_seed=seed, max_steps=50)
    assert [e.rollout for e in eps] == [0, 1]
    assert [e.episode_id for e in eps] == [f"L1_s{seed}_r0", f"L1_s{seed}_r1"]
    assert all(e.won for e in eps)  # each rollout starts fresh
    with pytest.raises(ValueError):
        play_group(WalkthroughPolicy(), path, 0, rcfg, game_seed=seed, max_steps=50)


@pytest.mark.cpu
def test_group_rollouts_differ(game, rcfg):
    seed, path = game
    cfg = RolloutConfig(prompt=rcfg.prompt, max_turns=10, level=1)
    eps = play_group(RandomPolicy(seed=0), path, 4, cfg, game_seed=seed, max_steps=50)
    sequences = {tuple(t.command for t in e.turns) for e in eps}
    assert len(sequences) > 1, "all rollouts identical: is the random stream restarted?"
