"""Shared fixtures. Markers (cpu, gpu, slow) are registered in pyproject.toml."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable

import pytest

from fagent.utils.config import LevelConfig, load_level


@pytest.fixture(scope="session")
def level1() -> LevelConfig:
    return load_level(1)


@pytest.fixture(scope="session")
def game_cache(tmp_path_factory) -> Callable[[LevelConfig, int], Path]:
    """Return get(level, seed) -> path. Builds each game once per test session with build_game."""
    from fagent.envs.generate import build_game

    root = tmp_path_factory.mktemp("games")
    cache: dict[tuple[int, int], Path] = {}

    def get(level: LevelConfig, seed: int) -> Path:
        key = (level.level, seed)
        if key not in cache:
            cache[key] = build_game(level, seed, root / f"level_{level.level}")
        return cache[key]

    return get


def close_quietly(env) -> None:
    """Close an env without letting an unimplemented close() hide the real test result."""
    with contextlib.suppress(NotImplementedError):
        env.close()
