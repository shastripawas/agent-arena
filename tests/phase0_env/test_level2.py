"""Level 2: the subquest setting, excluded seeds, and T6.1 (levels get harder)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from fagent.envs.generate import build_game, build_split
from fagent.envs.splits import seeds_for
from fagent.envs.textworld_env import TextWorldEnv
from fagent.utils.config import SPLITS, SeedRange, level_from_dict, load_level

pytestmark = pytest.mark.cpu


def test_quest_breadth_sets_the_number_of_points(level1, tmp_path):
    level = replace(level1, world_size=3, nb_objects=5, quest_length=6, quest_breadth=2)
    env = TextWorldEnv(build_game(level, 9_000_000, tmp_path), 50)
    try:
        assert env.reset().info["max_score"] == 2
    finally:
        env.close()


def test_quest_breadth_is_optional_and_checked(level1):
    assert level1.quest_breadth is None  # level-1 games are built exactly as before
    d = {"level": 9, "world_size": 1, "nb_objects": 1, "quest_length": 1, "max_episode_steps": 5,
         "splits": {s: {"start": i, "count": 1} for i, s in enumerate(SPLITS)}}
    assert level_from_dict(d | {"quest_breadth": 3}).quest_breadth == 3
    with pytest.raises(ValueError):
        level_from_dict(d | {"quest_breadth": 0})


def test_build_split_never_builds_excluded_seeds(level1, tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr("fagent.envs.generate.build_game", lambda lv, s, out: built.append(s) or out / f"seed_{s}.z8")
    level = replace(level1, splits={**level1.splits, "val": SeedRange(10, 4)}, exclude_seeds=frozenset({11, 12}))
    assert [p.name for p in build_split(level, "val", tmp_path)] == ["seed_10.z8", "seed_13.z8"]
    assert built == [10, 13]


def test_level_2_is_harder_than_level_1(level1):
    """T6.1, for the levels that exist."""
    two = load_level(2)
    dims = lambda lv: (lv.world_size, lv.nb_objects, lv.quest_length, lv.quest_breadth or 1)  # noqa: E731
    assert all(b >= a for a, b in zip(dims(level1), dims(two))) and dims(two) != dims(level1)


def test_level_2_has_the_planned_number_of_games(level1):
    two = load_level(2)
    playable = {s: set(seeds_for(two, s)) - two.exclude_seeds for s in SPLITS}
    assert {s: len(v) for s, v in playable.items()} == {"train": 200, "val": 50, "test": 100}
    assert not set().union(*playable.values()) & {x for s in SPLITS for x in seeds_for(level1, s)}
