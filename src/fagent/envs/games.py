"""List the playable game files of one split, leaving out excluded seeds.

Anything that plays a set of games (runner scripts, evaluation, training) gets its game
list from here, so an excluded seed can never slip into a run.
"""

from __future__ import annotations

from pathlib import Path

from fagent.envs.splits import seeds_for
from fagent.utils.config import LevelConfig


def game_paths(level: LevelConfig, split: str, games_root: Path) -> list[tuple[int, Path]]:
    """Return (seed, path) for every playable game of one split.

    Contract
    - Games live at `games_root / f"level_{level.level}" / split / f"seed_{seed}.z8"`,
      the layout scripts/make_games.py writes.
    - Covers every seed of `seeds_for(level, split)` except those in `level.exclude_seeds`,
      in increasing seed order.
    - If any non-excluded game file is missing, raise FileNotFoundError naming how many are
      missing and the first missing path (tell the user to run scripts/make_games.py).
    - Invalid split names raise ValueError (as seeds_for does).

    Inputs / outputs
    - level: a loaded level config.
    - split: "train", "val" or "test".
    - games_root: root folder of generated games, normally data/games.
    - returns: list of (seed, path) pairs.

    Edge cases to handle
    - An excluded seed whose file is missing (fine: it is skipped anyway).
    - An excluded seed that belongs to a different split (no effect on this split).

    Tests: test_game_paths_excludes, test_game_paths_missing
    Stuck? Ask the mentor: "stuck game_paths". Resources: PY-TEST
    """
    # MENTOR-WRITTEN (understanding mode)
    folder = Path(games_root) / f"level_{level.level}" / split
    # Seeds come from this split only, so other splits' files are never considered.
    pairs = [
        (seed, folder / f"seed_{seed}.z8")
        for seed in seeds_for(level, split)
        if seed not in level.exclude_seeds
    ]
    # A missing game is an error, never skipped: silently evaluating on fewer games would
    # change the result without anyone noticing.
    missing = [path for _, path in pairs if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} game file(s) missing for level {level.level} '{split}', first: "
            f"{missing[0]}. Run: python scripts/make_games.py --level {level.level} --splits {split}"
        )
    return pairs
