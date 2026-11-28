"""T1.8: metrics on hand-built episodes, and bootstrap intervals with hand-derived answers."""

import numpy as np
import pytest

from fagent.eval.metrics import bootstrap_ci, summarise
from fagent.rollout.schema import EpisodeRecord

pytestmark = pytest.mark.cpu


def ep(won, turns, invalid, score, max_score):
    return EpisodeRecord(
        episode_id=f"e{turns}{invalid}{score}", game_seed=1, level=1, rollout=0, policy="t",
        num_turns=turns, invalid_turns=invalid, final_score=score, max_score=max_score,
        won=won, lost=False, total_reward=None, turns=[],
    )


FIVE = [
    ep(True, 4, 0, 1, 1),
    ep(True, 6, 1, 1, 1),
    ep(False, 10, 5, 0, 1),
    ep(False, 10, 2, 1, 2),
    ep(True, 5, 0, 2, 2),
]


def test_metrics_known_input():
    """T1.8, by hand:
    win_rate            = 3 wins / 5                         = 0.6
    mean_norm_score     = (1/1 + 1/1 + 0/1 + 1/2 + 2/2) / 5  = 3.5 / 5 = 0.7
    mean_turns_on_wins  = (4 + 6 + 5) / 3                    = 5.0
    invalid_rate        = (0+1+5+2+0) / (4+6+10+10+5)        = 8 / 35
    """
    m = summarise(FIVE)
    assert m["n_episodes"] == 5
    assert m["win_rate"] == pytest.approx(0.6)
    assert m["mean_norm_score"] == pytest.approx(0.7)
    assert m["mean_turns_on_wins"] == pytest.approx(5.0)
    assert m["invalid_rate"] == pytest.approx(8 / 35)


def test_metrics_no_wins():
    m = summarise([ep(False, 10, 0, 0, 1), ep(False, 7, 7, 0, 3)])
    assert m["win_rate"] == 0.0
    assert m["mean_turns_on_wins"] is None
    assert m["invalid_rate"] == pytest.approx(7 / 17)


def test_metrics_empty():
    with pytest.raises(ValueError):
        summarise([])


def test_bootstrap_known_cases():
    """Hand-derived. For values [0, 1], a resample of size 2 has mean 0 (prob 1/4),
    0.5 (prob 1/2) or 1 (prob 1/4).
    - alpha 0.05: the 2.5th and 97.5th percentiles fall in the 0 and 1 masses -> (0, 1).
    - alpha 0.6: the 30th and 70th percentiles both fall in the 0.5 mass (which spans the
      25th to 75th percentile) -> (0.5, 0.5).
    """
    assert bootstrap_ci([0.0, 1.0], n=10000, alpha=0.05, seed=0) == pytest.approx((0.0, 1.0))
    assert bootstrap_ci([0.0, 1.0], n=10000, alpha=0.6, seed=0) == pytest.approx((0.5, 0.5))
    assert bootstrap_ci([0.7] * 9, n=500, alpha=0.05, seed=1) == pytest.approx((0.7, 0.7))
    assert bootstrap_ci([0.3], n=100, alpha=0.05, seed=1) == pytest.approx((0.3, 0.3))


def test_bootstrap_properties():
    values = np.random.default_rng(42).random(50).tolist()
    lo, hi = bootstrap_ci(values, n=2000, alpha=0.05, seed=7)
    assert lo <= float(np.mean(values)) <= hi
    assert (lo, hi) == bootstrap_ci(values, n=2000, alpha=0.05, seed=7)  # deterministic
    lo90, hi90 = bootstrap_ci(values, n=2000, alpha=0.10, seed=7)
    assert lo <= lo90 and hi90 <= hi  # smaller alpha, wider interval
    # Does not touch global random state.
    np.random.seed(0)
    before = np.random.random()
    np.random.seed(0)
    bootstrap_ci(values, n=100, alpha=0.05, seed=3)
    assert np.random.random() == before


def test_bootstrap_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([], n=10, alpha=0.05, seed=0)
