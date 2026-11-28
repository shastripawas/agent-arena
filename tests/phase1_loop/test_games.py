"""game_paths: the playable games of a split, excluded seeds left out."""

from dataclasses import replace

import pytest

from fagent.envs.games import game_paths
from fagent.utils.config import SeedRange

pytestmark = pytest.mark.cpu


@pytest.fixture
def small(level1):
    return replace(
        level1,
        splits={"train": SeedRange(10, 4), "val": SeedRange(20, 2), "test": SeedRange(30, 2)},
        exclude_seeds=frozenset({11, 21}),
    )


def _touch(root, split, seeds):
    d = root / "level_1" / split
    d.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        (d / f"seed_{s}.z8").write_bytes(b"")


def test_game_paths_excludes(small, tmp_path):
    _touch(tmp_path, "train", [10, 12, 13])  # 11 is excluded and missing: fine
    got = game_paths(small, "train", tmp_path)
    assert got == [(s, tmp_path / "level_1" / "train" / f"seed_{s}.z8") for s in (10, 12, 13)]
    _touch(tmp_path, "val", [20, 21])
    assert [s for s, _ in game_paths(small, "val", tmp_path)] == [20]


def test_game_paths_missing(small, tmp_path):
    _touch(tmp_path, "test", [30])
    with pytest.raises(FileNotFoundError):
        game_paths(small, "test", tmp_path)
    with pytest.raises(ValueError):
        game_paths(small, "Test", tmp_path)
