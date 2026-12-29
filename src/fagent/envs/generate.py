"""Build TextWorld games from a level config by calling the `tw-make custom` command.

Each game is fully determined by (level settings, seed), so a game file can always be
rebuilt instead of stored, and a split is just a list of seeds.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from fagent.envs.splits import seeds_for
from fagent.utils.config import LevelConfig


def build_game(level: LevelConfig, seed: int, out_dir: Path) -> Path:
    """Generate one TextWorld game for a level and a seed using `tw-make custom`.

    Contract
    - Writes the game to `out_dir / f"seed_{seed}.z8"` and returns that path.
      Creates `out_dir` (and parents) if it does not exist. tw-make also writes
      `.json` and `.ni` files next to the `.z8`; leave them there.
    - World size, number of objects, quest length, quest breadth (if set) and only_last_action
      (goal text) are taken from `level`.
      Nothing about difficulty is hard-coded.
    - The same (level, seed) gives the same game every time, in any directory.
    - If a file for this seed already exists, it is rebuilt (overwritten), not skipped.
    - If tw-make fails, raise RuntimeError whose message includes tw-make's stderr.
      Never return a path unless the file was actually produced.

    Inputs / outputs
    - level: a loaded level config.
    - seed: the game seed.
    - out_dir: directory to write into.
    - returns: path to the `.z8` game file.

    Edge cases to handle
    - out_dir does not exist yet (nested several levels deep).
    - A game for this seed already exists in out_dir.
    - Settings tw-make cannot satisfy (for example world_size = 0).

    Tests: T0.2, T0.3, test_build_game_failure_raises (also used by T0.5 to T0.7)
    Stuck? Ask the mentor: "stuck build_game". Resources: TW-DOCS, TW-MAKE
    """
    # MENTOR-WRITTEN (understanding mode)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    game_file = out_dir / f"seed_{seed}.z8"

    # Remove any old file first, so a failed rebuild can never leave a stale game
    # behind that looks like a successful one.
    game_file.unlink(missing_ok=True)

    cmd = [
        _tw_make(), "custom",
        "--world-size", str(level.world_size),
        "--nb-objects", str(level.nb_objects),
        "--quest-length", str(level.quest_length),
        "--seed", str(seed),  # the seed is what makes the game reproducible
        "--output", str(game_file),
        "--force",  # overwrite the .json/.ni companions if present
        "--silent",
    ]
    if level.only_last_action:  # goal names only the final action (same world, same walkthrough)
        cmd.append("--only-last-action")
    if level.quest_breadth is not None:
        cmd += ["--quest-breadth", str(level.quest_breadth)]
    result = subprocess.run(cmd, capture_output=True, text=True)

    # tw-make is a separate program: its exit code is the only reliable failure signal.
    if result.returncode != 0 or not game_file.is_file():
        raise RuntimeError(
            f"tw-make failed for level {level.level}, seed {seed} "
            f"(exit code {result.returncode}):\n{result.stderr.strip()}"
        )
    return game_file


def _tw_make() -> str:
    """Path of the tw-make executable: next to this Python first, then on PATH."""
    # MENTOR-WRITTEN (understanding mode)
    beside_python = Path(sys.executable).parent / "tw-make"
    if beside_python.is_file():
        return str(beside_python)
    found = shutil.which("tw-make")
    if found is None:
        raise RuntimeError("tw-make not found: is TextWorld installed in this environment?")
    return found


def build_split(level: LevelConfig, split: str, out_dir: Path) -> list[Path]:
    """Build every game in one split of a level.

    Contract
    - One game per seed in `seeds_for(level, split)` except those in `level.exclude_seeds`,
      each written exactly as build_game would write it, into `out_dir`.
    - A seed whose `.z8` file already exists in out_dir is skipped, not regenerated.
    - Returns the paths of all the split's games (built now or earlier), in increasing
      seed order.

    Inputs / outputs
    - level: a loaded level config.
    - split: "train", "val" or "test".
    - out_dir: directory for this split's games (for example data/games/level_1/train).
    - returns: list of `.z8` paths, one per seed that is not excluded.

    Edge cases to handle
    - Empty or missing out_dir.
    - A partly built directory (some seeds present, some missing).
    - Being called twice in a row (the second call should build nothing).

    Tests: test_build_split_skips_existing
    Stuck? Ask the mentor: "stuck build_split". Resources: TW-MAKE
    """
    # MENTOR-WRITTEN (understanding mode)
    out_dir = Path(out_dir)
    paths: list[Path] = []
    for seed in seeds_for(level, split):  # increasing order; raises on a bad split/config
        if seed in level.exclude_seeds:  # may be impossible to build (level 2)
            continue
        game_file = out_dir / f"seed_{seed}.z8"
        if not game_file.is_file():
            game_file = build_game(level, seed, out_dir)
        paths.append(game_file)  # skipped games are still part of the split
    return paths
