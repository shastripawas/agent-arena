"""T3.1–T3.3 and the invalid-turn rules (decision 4: off-list commands count as invalid).

Expected values are worked out by hand in the comments.
"""

import random

import pytest

from fagent.reward.reward import compute_reward, turn_is_invalid
from fagent.utils.config import RewardConfig

CFG = RewardConfig(invalid_penalty=0.02, penalise_offlist=True)


def episode_rewards(scores, max_score, invalid, cfg=CFG):
    """Rewards for a sequence of cumulative scores (starting from 0 before turn 0)."""
    prev, out = 0, []
    for s, bad in zip(scores, invalid):
        out.append(compute_reward(prev, s, max_score, bad, cfg))
        prev = s
    return out


@pytest.mark.cpu
def test_reward_example_game():
    """T3.1: scores 1, 1, 2, 2, 3 of 3.
    Gains 1, 0, 1, 0, 1 -> rewards 1/3, 0, 1/3, 0, 1/3; return 3 * 1/3 = 1.0."""
    r = episode_rewards([1, 1, 2, 2, 3], 3, [False] * 5)
    assert r == pytest.approx([1 / 3, 0.0, 1 / 3, 0.0, 1 / 3], abs=1e-12)
    assert sum(r) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.cpu
def test_reward_invalid_penalty():
    """T3.2: an invalid turn with no score change gives exactly -c = -0.02."""
    assert compute_reward(2, 2, 3, True, CFG) == -0.02
    assert compute_reward(0, 0, 1, True, RewardConfig(0.1, True)) == -0.1


@pytest.mark.cpu
def test_invalid_turn_that_scores():
    """An off-list command the game still accepts and scores on: 1/2 gain - 0.02 = 0.48."""
    assert compute_reward(0, 1, 2, True, CFG) == pytest.approx(0.48, abs=1e-12)


@pytest.mark.cpu
def test_sparse_reward_level1_win():
    """Level-1 shape: 0 on every turn, then the winning action. Return 1.0; with two invalid
    turns, 1.0 - 2 * 0.02 = 0.96."""
    assert sum(episode_rewards([0, 0, 0, 1], 1, [False] * 4)) == pytest.approx(1.0, abs=1e-12)
    assert sum(episode_rewards([0, 0, 0, 1], 1, [True, False, True, False])) == pytest.approx(0.96, abs=1e-12)


@pytest.mark.cpu
def test_return_bounds():
    """T3.3: any valid winning episode returns 1.0; any episode returns <= 1.0."""
    rng = random.Random(0)
    for _ in range(500):
        max_score = rng.randint(1, 5)
        n = rng.randint(1, 50)
        # non-decreasing cumulative scores in [0, max_score]
        scores = sorted(rng.randint(0, max_score) for _ in range(n))
        won = scores[-1] == max_score
        invalid = [rng.random() < 0.3 for _ in range(n)]
        assert sum(episode_rewards(scores, max_score, invalid)) <= 1.0 + 1e-9
        if won:
            assert sum(episode_rewards(scores, max_score, [False] * n)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.cpu
def test_zero_max_score_rejected():
    with pytest.raises(ValueError):
        compute_reward(0, 0, 0, False, CFG)


# ---------------------------------------------------------------- invalid-turn rules

ADMISSIBLE = ["go east", "take key from chest", "look"]


@pytest.mark.cpu
def test_no_command_is_invalid():
    assert turn_is_invalid(None, ADMISSIBLE, CFG)
    assert turn_is_invalid(None, None, CFG)


@pytest.mark.cpu
def test_offlist_command_is_invalid():
    assert turn_is_invalid("unlock door with key", ADMISSIBLE, CFG)
    assert not turn_is_invalid("go east", ADMISSIBLE, CFG)


@pytest.mark.cpu
def test_admissible_match_ignores_case_and_spaces():
    assert not turn_is_invalid("  Take  KEY from   chest ", ADMISSIBLE, CFG)


@pytest.mark.cpu
def test_offlist_rule_switch():
    off = RewardConfig(invalid_penalty=0.02, penalise_offlist=False)
    assert not turn_is_invalid("unlock door with key", ADMISSIBLE, off)
    assert turn_is_invalid(None, ADMISSIBLE, off)


@pytest.mark.cpu
def test_no_admissible_list_only_format_rule():
    assert not turn_is_invalid("unlock door with key", None, CFG)
