"""How much learning signal GRPO would get from a set of games.

GRPO learns only from groups whose returns differ: a group where all G rollouts win (or all
lose) has zero advantage everywhere. This module summarises, from recorded groups, the share of
games that would give signal. It is the Phase 3 -> 4 readiness check (BUILD_PLAN Phase 3 handoff).
"""

from __future__ import annotations

from fagent.rollout.schema import EpisodeRecord


def group_signal(episodes: list[EpisodeRecord], tol: float = 1e-9) -> dict:
    """Summarise reward variance per game group.

    Contract
    - Groups episodes by game_seed (one group = all rollouts of one game).
    - An episode's return is its total_reward (must not be None: ValueError otherwise).
    - Returns a dict with:
      n_games, group_sizes (sorted list of distinct sizes),
      frac_nonzero_variance (groups whose returns are not all equal within tol),
      frac_all_won, frac_all_lost (by the episodes' `won` flags),
      frac_signal_from_penalty_only (all won or all lost, yet returns differ: the only
      signal comes from invalid penalties).

    Tests: test_signal.py
    Stuck? Ask the mentor: "stuck group_signal". Resources: GRPO-TRL, DAPO
    """
    # MENTOR-WRITTEN (understanding mode)
    groups: dict[int, list[EpisodeRecord]] = {}
    for e in episodes:
        if e.total_reward is None:
            raise ValueError(f"{e.episode_id}: total_reward is None (run with a reward config)")
        groups.setdefault(e.game_seed, []).append(e)
    if not groups:
        raise ValueError("no episodes")

    n = len(groups)
    varied = all_won = all_lost = penalty_only = 0
    for eps in groups.values():
        returns = [e.total_reward for e in eps]
        differs = max(returns) - min(returns) > tol  # GRPO gets a non-zero advantage somewhere
        won = all(e.won for e in eps)
        lost = not any(e.won for e in eps)
        varied += differs
        all_won += won
        all_lost += lost
        penalty_only += differs and (won or lost)  # same outcome, returns differ only by penalties
    return {
        "n_games": n,
        "group_sizes": sorted({len(eps) for eps in groups.values()}),
        "frac_nonzero_variance": varied / n,
        "frac_all_won": all_won / n,
        "frac_all_lost": all_lost / n,
        "frac_signal_from_penalty_only": penalty_only / n,
    }
