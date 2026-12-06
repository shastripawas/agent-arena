"""The per-turn reward: what the agent is trained to maximise.

Reward = the turn's gain in game score as a fraction of the game's maximum score, minus a small
penalty when the turn was wasted on an invalid command. Constants live in configs/reward.yaml and
are frozen after Phase 3, so Phases 4 and 5 are compared on the same reward.
"""

from __future__ import annotations

from fagent.utils.config import RewardConfig


def turn_is_invalid(command: str | None, admissible: list[str] | None, cfg: RewardConfig) -> bool:
    """Decide whether a turn earns the invalid penalty (DECISIONS.md 2026-12-06, decision 4).

    Contract
    - Invalid when there is no command (the reply had no COMMAND: line).
    - Also invalid when cfg.penalise_offlist is true and the command is not one of the
      admissible commands offered for that turn (the list the game gave BEFORE the command).
      The comparison ignores letter case and repeated or surrounding spaces.
    - If admissible is None, only the no-command rule applies.

    Tests: test_reward.py (invalid rules)
    Stuck? Ask the mentor: "stuck turn_is_invalid". Resources: GUIDE-PROJECT
    """
    # MENTOR-WRITTEN (understanding mode)
    if command is None:
        return True  # no COMMAND: line: nothing reached the game
    if not cfg.penalise_offlist or admissible is None:
        return False

    def norm(s: str) -> str:
        return " ".join(s.lower().split())

    return norm(command) not in {norm(a) for a in admissible}


def compute_reward(prev_score: int, score: int, max_score: int, invalid: bool, cfg: RewardConfig) -> float:
    """Reward for one turn.

    Contract
    - (score - prev_score) / max_score, minus cfg.invalid_penalty if invalid.
    - Scores are TextWorld's cumulative scores before and after the turn.
    - A winning episode with no invalid turns has rewards summing to exactly 1.0; no
      episode's rewards sum to more than 1.0.
    - max_score must be positive: otherwise ValueError (a game without points cannot be
      normalised, and must not silently give zero reward).

    Inputs / outputs
    - prev_score, score: cumulative score before and after this turn.
    - max_score: the game's maximum score.
    - invalid: from turn_is_invalid.
    - returns: a float.

    Tests: T3.1, T3.2, T3.3
    Stuck? Ask the mentor: "stuck compute_reward". Resources: GUIDE-PROJECT, REWARD-SHAPING, PRACT-GUIDE
    """
    # MENTOR-WRITTEN (understanding mode)
    if max_score <= 0:
        raise ValueError(f"max_score must be positive, got {max_score}")
    # TextWorld's score is cumulative: the turn's reward is the gain, so a win sums to 1.
    reward = (score - prev_score) / max_score
    if invalid:
        reward -= cfg.invalid_penalty
    return reward
