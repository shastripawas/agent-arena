"""Load YAML configs from `configs/` into typed, frozen dataclasses.

Plumbing (mentor-written): it only parses and type-checks files. Rules about what the
values mean (for example, that split ranges must not overlap) live in the modules that use them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SPLITS: tuple[str, ...] = ("train", "val", "test")


def config_dir() -> Path:
    """Return the configs directory: $FAGENT_CONFIG_DIR if set, else `<repo>/configs`."""
    env = os.environ.get("FAGENT_CONFIG_DIR")
    if env:
        return Path(env)
    # src/fagent/utils/config.py -> parents[3] is the repository root
    return Path(__file__).resolve().parents[3] / "configs"


@dataclass(frozen=True)
class SeedRange:
    """A block of consecutive game seeds: `count` seeds, the first one being `start`."""

    start: int
    count: int


@dataclass(frozen=True)
class LevelConfig:
    """One difficulty level, as written in `configs/games/level_N.yaml`."""

    level: int
    world_size: int  # number of rooms (tw-make --world-size)
    nb_objects: int  # minimum number of objects (tw-make --nb-objects)
    quest_length: int  # actions the quest needs (tw-make --quest-length)
    max_episode_steps: int  # turn cap per episode
    splits: dict[str, SeedRange]  # keys: exactly SPLITS


def _require_int(d: dict[str, Any], key: str, where: str, minimum: int) -> int:
    if key not in d:
        raise ValueError(f"{where}: missing key '{key}'")
    value = d[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: '{key}' must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{where}: '{key}' must be >= {minimum}, got {value}")
    return value


def level_from_dict(d: dict[str, Any], where: str = "level config") -> LevelConfig:
    """Build a LevelConfig from a parsed YAML mapping, checking keys and types."""
    if not isinstance(d, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(d).__name__}")
    raw_splits = d.get("splits")
    if not isinstance(raw_splits, dict) or set(raw_splits) != set(SPLITS):
        raise ValueError(f"{where}: 'splits' must have exactly the keys {SPLITS}")
    splits = {
        name: SeedRange(
            start=_require_int(raw_splits[name], "start", f"{where} splits.{name}", 0),
            count=_require_int(raw_splits[name], "count", f"{where} splits.{name}", 1),
        )
        for name in SPLITS
    }
    return LevelConfig(
        level=_require_int(d, "level", where, 1),
        world_size=_require_int(d, "world_size", where, 0),
        nb_objects=_require_int(d, "nb_objects", where, 0),
        quest_length=_require_int(d, "quest_length", where, 1),
        max_episode_steps=_require_int(d, "max_episode_steps", where, 1),
        splits=splits,
    )


def load_level(level: int, root: Path | None = None) -> LevelConfig:
    """Load `configs/games/level_<level>.yaml`."""
    path = (root or config_dir()) / "games" / f"level_{level}.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = level_from_dict(yaml.safe_load(f), where=str(path))
    if cfg.level != level:
        raise ValueError(f"{path}: file says level {cfg.level}, expected {level}")
    return cfg


def list_levels(root: Path | None = None) -> list[int]:
    """Level numbers for which `configs/games/level_N.yaml` exists, ascending."""
    games = (root or config_dir()) / "games"
    levels = []
    for p in games.glob("level_*.yaml"):
        suffix = p.stem.removeprefix("level_")
        if suffix.isdigit():
            levels.append(int(suffix))
    return sorted(levels)
