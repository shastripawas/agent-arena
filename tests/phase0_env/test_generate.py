"""T0.2, T0.3 and build_split: game generation is deterministic and config-driven."""

from dataclasses import replace

import pytest

from fagent.envs.generate import build_game, build_split
from fagent.envs.textworld_env import TextWorldEnv
from fagent.utils.config import SeedRange

from ..conftest import close_quietly

pytestmark = pytest.mark.cpu


def _opening(path, max_steps):
    """(opening observation, objective, walkthrough) of a game file."""
    env = TextWorldEnv(path, max_steps)
    try:
        r = env.reset()
        return r.observation, r.info["objective"], list(r.info["policy_commands"])
    finally:
        close_quietly(env)


def test_generate_deterministic(level1, game_cache, tmp_path):
    """T0.2: the same config and seed, built twice in different places, give the same game."""
    seed = level1.splits["train"].start
    a = game_cache(level1, seed)
    b = build_game(level1, seed, tmp_path / "second" / "nested")

    assert b == tmp_path / "second" / "nested" / f"seed_{seed}.z8"
    assert a.name == b.name == f"seed_{seed}.z8"
    assert a.is_file() and b.is_file()
    assert _opening(a, level1.max_episode_steps) == _opening(b, level1.max_episode_steps)


def test_seeds_differ(level1, game_cache):
    """T0.3: two different seeds give different walkthroughs."""
    s0 = level1.splits["train"].start
    s1 = s0 + 1  # checked by the mentor: these two level-1 seeds differ
    _, _, walk0 = _opening(game_cache(level1, s0), level1.max_episode_steps)
    _, _, walk1 = _opening(game_cache(level1, s1), level1.max_episode_steps)
    assert walk0 != walk1


def test_build_game_failure_raises(level1, tmp_path):
    """A setting tw-make cannot build must raise RuntimeError and leave no game file."""
    impossible = replace(level1, world_size=0)
    with pytest.raises(RuntimeError) as err:
        build_game(impossible, 7, tmp_path)
    # NotImplementedError is a subclass of RuntimeError; the stub must not pass this test.
    assert not isinstance(err.value, NotImplementedError)
    assert not (tmp_path / "seed_7.z8").exists()


def test_build_split_skips_existing(level1, tmp_path):
    """build_split builds each seed once, returns paths in seed order, and skips existing files."""
    cfg = replace(level1, splits={**level1.splits, "val": SeedRange(start=5_000, count=2)})
    out = tmp_path / "level_1" / "val"

    paths = build_split(cfg, "val", out)
    assert paths == [out / "seed_5000.z8", out / "seed_5001.z8"]
    assert all(p.is_file() for p in paths)
    mtimes = [p.stat().st_mtime_ns for p in paths]

    # Second call: nothing rebuilt.
    again = build_split(cfg, "val", out)
    assert again == paths
    assert [p.stat().st_mtime_ns for p in again] == mtimes

    # Partly built directory: only the missing game is rebuilt.
    paths[1].unlink()
    third = build_split(cfg, "val", out)
    assert third == paths
    assert paths[1].is_file()
    assert paths[0].stat().st_mtime_ns == mtimes[0]


def test_only_last_action_changes_goal_only(level1, tmp_path):
    """only_last_action: same world and walkthrough, but the goal no longer lists the steps."""
    seed = level1.splits["test"].start
    full = build_game(replace(level1, only_last_action=False), seed, tmp_path / "full")
    last = build_game(replace(level1, only_last_action=True), seed, tmp_path / "last")
    obs_f, goal_f, walk_f = _opening(full, level1.max_episode_steps)
    obs_l, goal_l, walk_l = _opening(last, level1.max_episode_steps)
    assert walk_f == walk_l and obs_f.replace(goal_f, "") == obs_l.replace(goal_l, "")
    assert goal_f != goal_l
    # Checked by the mentor for this seed: the full goal mentions the first step ("cabinet"),
    # the last-action goal only the final one (unlock the safe).
    assert "cabinet" in goal_f and "cabinet" not in goal_l and "safe" in goal_l
