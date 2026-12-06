"""The runner fills rewards and cleans observations (BUILD_PLAN Phase 3 build step 2), on real games."""

import re
from dataclasses import replace

import pytest

from fagent.agent.policies import WalkthroughPolicy
from fagent.envs.textworld_env import TextWorldEnv
from fagent.rollout.runner import RolloutConfig, play_episode
from fagent.utils.config import RewardConfig, load_prompt

from ..conftest import close_quietly
from ..phase1_loop.test_runner import ScriptedPolicy

REWARD = RewardConfig(invalid_penalty=0.02, penalise_offlist=True)
STATUS = re.compile(r"-= .+ =-\d+/\d+")


@pytest.fixture
def game(level1, game_cache):
    seed = level1.splits["train"].start
    return seed, game_cache(level1, seed)


def _play(policy, game, cfg):
    seed, path = game
    env = TextWorldEnv(path, cfg.max_turns)
    try:
        return play_episode(policy, env, cfg, game_seed=seed)
    finally:
        close_quietly(env)


def _cfg(level1, **prompt_changes):
    return RolloutConfig(prompt=replace(load_prompt(), **prompt_changes), max_turns=level1.max_episode_steps,
                         level=1, reward=REWARD)


@pytest.mark.cpu
def test_walkthrough_win_returns_one(level1, game):
    """Walkthrough commands are admissible and win: every reward >= 0, return exactly 1.0."""
    ep = _play(WalkthroughPolicy(), game, _cfg(level1))
    assert ep.won
    assert all(isinstance(t.reward, float) for t in ep.turns)
    assert ep.total_reward == pytest.approx(sum(t.reward for t in ep.turns), abs=1e-12)
    assert ep.total_reward == pytest.approx(1.0, abs=1e-12)


@pytest.mark.cpu
def test_invalid_and_offlist_turns_penalised(level1, game):
    """Turn 0: no COMMAND line -> -0.02. Turn 1: off-list command -> -0.02 (game is stepped).
    Turn 2: 'look' is admissible and scores nothing -> 0.0."""
    cfg = replace(_cfg(level1), max_turns=3)
    outputs = ["thinking only", "COMMAND: unlock door with key", "COMMAND: look"]
    ep = _play(ScriptedPolicy(outputs), game, cfg)
    assert [t.reward for t in ep.turns] == pytest.approx([-0.02, -0.02, 0.0], abs=1e-12)
    assert ep.total_reward == pytest.approx(-0.04, abs=1e-12)
    assert ep.turns[1].valid  # `valid` keeps its Phase 1 meaning: the reply parsed


@pytest.mark.cpu
def test_prompt_uses_clean_text_records_keep_raw(level1, game):
    ep = _play(WalkthroughPolicy(), game, _cfg(level1, clean_observations=True))
    for t in ep.turns:
        user = t.prompt[1]["content"]
        assert not STATUS.search(user) and "$$" not in user
    assert any(STATUS.search(t.observation) for t in ep.turns)  # raw text kept in records


@pytest.mark.cpu
def test_cleaning_off_keeps_phase2_prompt(level1, game):
    ep = _play(WalkthroughPolicy(), game, _cfg(level1, clean_observations=False))
    assert "$$" in ep.turns[0].prompt[1]["content"]


@pytest.mark.cpu
def test_no_reward_config_keeps_none(level1, game):
    cfg = replace(_cfg(level1), reward=None)
    ep = _play(WalkthroughPolicy(), game, cfg)
    assert ep.total_reward is None and all(t.reward is None for t in ep.turns)


@pytest.mark.cpu
def test_admissible_header_from_config(level1, game):
    ep = _play(WalkthroughPolicy(), game, _cfg(level1, admissible_header="Valid commands (copy one exactly):"))
    assert "Valid commands (copy one exactly):\n" in ep.turns[0].prompt[1]["content"]
