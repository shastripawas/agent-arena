"""Train / validation / test seed ranges for each difficulty level.

Seeds define the splits, so keeping these ranges disjoint is what guarantees that
test games are never seen during training.
"""

from __future__ import annotations

from itertools import combinations

from fagent.utils.config import SPLITS, LevelConfig, SeedRange


def seeds_for(level: LevelConfig, split: str) -> range:
    """Return the seeds that make up one split of one level.

    Contract
    - The seeds come from `level.splits[split]`, a SeedRange: the result holds exactly
      `count` consecutive seeds and the first one is `start`.
    - The three splits of a level never share a seed. If any two of the level's split
      ranges overlap, raise ValueError naming the two splits, whichever split was asked for.
    - Split names are exactly those in SPLITS ("train", "val", "test"), case-sensitive.
      Any other name raises ValueError.
    - Nothing is hard-coded: changing the YAML changes the result.

    Inputs / outputs
    - level: a loaded level config (see fagent.utils.config.load_level).
    - split: "train", "val" or "test".
    - returns: a `range` of int seeds.

    Edge cases to handle
    - count == 1.
    - Two ranges that touch (one ends right before the next begins): allowed.
    - Two ranges that share exactly one seed: not allowed.
    - "Train", "validation", "" as the split name.

    Tests: T0.4
    Stuck? Ask the mentor: "stuck seeds_for". Resources: PY-TEST
    """
    # MENTOR-WRITTEN (understanding mode)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")

    # Check every pair of splits, not only the requested one: a bad config must
    # never be usable, whichever split a caller happens to ask for first.
    for a, b in combinations(SPLITS, 2):
        if _overlaps(level.splits[a], level.splits[b]):
            raise ValueError(
                f"level {level.level}: seed ranges of '{a}' and '{b}' overlap "
                f"({_describe(level.splits[a])} vs {_describe(level.splits[b])})"
            )

    r = level.splits[split]
    return range(r.start, r.start + r.count)  # stop is exclusive: exactly `count` seeds


def _overlaps(a: SeedRange, b: SeedRange) -> bool:
    """True if the two blocks of seeds share at least one seed."""
    # MENTOR-WRITTEN (understanding mode)
    return a.start < b.start + b.count and b.start < a.start + a.count


def _describe(r: SeedRange) -> str:
    # MENTOR-WRITTEN (understanding mode)
    return f"{r.start}..{r.start + r.count - 1}"
