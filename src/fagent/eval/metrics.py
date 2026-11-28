"""Summary metrics over recorded episodes, with bootstrap confidence intervals.

Every result in the project (random floor, baseline, trained) is reported through these
functions, so they must match hand-computed values exactly.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from fagent.rollout.schema import EpisodeRecord


def summarise(episodes: Sequence[EpisodeRecord]) -> dict[str, float | int | None]:
    """Compute the headline metrics for a set of episodes.

    Contract (keys of the returned dict)
    - "n_episodes": number of episodes.
    - "win_rate": fraction of episodes won.
    - "mean_norm_score": mean over episodes of final_score / max_score.
    - "mean_turns_on_wins": mean num_turns over WON episodes only; None if none was won.
    - "invalid_rate": total invalid turns / total turns, over all episodes (turn-weighted,
      not a mean of per-episode rates).
    Uses only the summary fields of each EpisodeRecord (turns may be empty).

    Edge cases to handle
    - No episodes -> ValueError.
    - No wins.
    - max_score that differs between games.

    Tests: T1.8
    Stuck? Ask the mentor: "stuck summarise". Resources: KARPATHY-RECIPE
    """
    # MENTOR-WRITTEN (understanding mode)
    if not episodes:
        raise ValueError("summarise needs at least one episode")
    if any(e.max_score <= 0 for e in episodes):
        raise ValueError("every episode needs max_score > 0 to normalise its score")

    n = len(episodes)
    wins = [e for e in episodes if e.won]
    total_turns = sum(e.num_turns for e in episodes)
    return {
        "n_episodes": n,
        "win_rate": len(wins) / n,
        "mean_norm_score": sum(e.final_score / e.max_score for e in episodes) / n,
        # Over wins only: averaging in losses would mix in the turn cap.
        "mean_turns_on_wins": sum(e.num_turns for e in wins) / len(wins) if wins else None,
        # Turn-weighted: long episodes count for more turns.
        "invalid_rate": sum(e.invalid_turns for e in episodes) / total_turns if total_turns else 0.0,
    }


def bootstrap_ci(values: Sequence[float], n: int, alpha: float, seed: int) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of `values`.

    Contract
    - Draws n resamples of len(values) items each, WITH replacement, and computes each
      resample's mean. Returns the alpha/2 and 1 - alpha/2 percentiles of those means.
    - Deterministic for a given seed; uses its own random generator (no global state).
    - lo <= hi.

    Edge cases to handle
    - Empty values -> ValueError.
    - All values equal -> (v, v).
    - A single value.

    Tests: T1.8, test_bootstrap_known_cases
    Stuck? Ask the mentor: "stuck bootstrap_ci". Resources: STATS-BOOT
    """
    # MENTOR-WRITTEN (understanding mode)
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    if n < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("need n >= 1 and 0 < alpha < 1")

    rng = np.random.default_rng(seed)  # own generator: global random state untouched
    picks = rng.integers(0, data.size, size=(n, data.size))  # with replacement
    means = data[picks].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
