"""group_signal: the share of games where a group of rollouts gives GRPO a learning signal."""

import pytest

from fagent.eval.signal import group_signal
from fagent.rollout.schema import EpisodeRecord


def ep(seed, rollout, won, ret):
    return EpisodeRecord(
        episode_id=f"L1_s{seed}_r{rollout}", game_seed=seed, level=1, rollout=rollout, policy="t",
        num_turns=5, invalid_turns=0, final_score=int(won), max_score=1, won=won, lost=False,
        total_reward=ret,
    )


# Game 1: both win, returns 1.0, 1.0   -> no variance, all won
# Game 2: win 1.0, loss 0.0             -> variance
# Game 3: both lose, 0.0, 0.0           -> no variance, all lost
# Game 4: both win, 1.0 and 0.98        -> variance, but only from an invalid penalty
EPISODES = [
    ep(1, 0, True, 1.0), ep(1, 1, True, 1.0),
    ep(2, 0, True, 1.0), ep(2, 1, False, 0.0),
    ep(3, 0, False, 0.0), ep(3, 1, False, 0.0),
    ep(4, 0, True, 1.0), ep(4, 1, True, 0.98),
]


@pytest.mark.cpu
def test_group_signal_fractions():
    s = group_signal(EPISODES)
    assert s["n_games"] == 4
    assert s["group_sizes"] == [2]
    assert s["frac_nonzero_variance"] == pytest.approx(2 / 4)   # games 2 and 4
    assert s["frac_all_won"] == pytest.approx(2 / 4)            # games 1 and 4
    assert s["frac_all_lost"] == pytest.approx(1 / 4)           # game 3
    assert s["frac_signal_from_penalty_only"] == pytest.approx(1 / 4)  # game 4


@pytest.mark.cpu
def test_group_signal_needs_rewards():
    with pytest.raises(ValueError):
        group_signal([ep(1, 0, True, None)])
