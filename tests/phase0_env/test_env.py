"""T0.5, T0.6, T0.7: the environment wrapper's contract."""

import pytest

from fagent.envs.textworld_env import INFO_KEYS, StepResult, TextWorldEnv, is_blocked

from ..conftest import close_quietly


@pytest.fixture
def env(level1, game_cache):
    seed = level1.splits["train"].start
    e = TextWorldEnv(game_cache(level1, seed), max_steps=level1.max_episode_steps)
    yield e
    close_quietly(e)


def _check_info(info):
    missing = set(INFO_KEYS) - set(info)
    assert not missing, f"info is missing {sorted(missing)}"
    assert isinstance(info["objective"], str) and info["objective"]
    assert isinstance(info["admissible_commands"], list)
    assert all(isinstance(c, str) for c in info["admissible_commands"])
    assert isinstance(info["max_score"], int) and info["max_score"] > 0
    assert isinstance(info["won"], bool) and isinstance(info["lost"], bool)
    assert isinstance(info["policy_commands"], list) and info["policy_commands"]


@pytest.mark.cpu
def test_env_contract(env):
    """T0.5: reset() gives text plus the requested infos; step() gives obs, numeric score, bool done, info."""
    r = env.reset()
    assert isinstance(r, StepResult)
    assert isinstance(r.observation, str) and r.observation.strip()
    assert r.score == 0
    assert r.done is False
    _check_info(r.info)

    s = env.step("look")
    assert isinstance(s, StepResult)
    assert isinstance(s.observation, str) and s.observation.strip()
    assert isinstance(s.score, int) and not isinstance(s.score, bool)
    assert isinstance(s.done, bool)
    _check_info(s.info)


@pytest.mark.cpu
def test_step_before_reset_raises(level1, game_cache):
    e = TextWorldEnv(game_cache(level1, level1.splits["train"].start), max_steps=5)
    try:
        with pytest.raises(RuntimeError) as err:
            e.step("look")
        # NotImplementedError is a subclass of RuntimeError; the stub must not pass this test.
        assert not isinstance(err.value, NotImplementedError)
    finally:
        close_quietly(e)


@pytest.mark.cpu
def test_missing_game_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        TextWorldEnv(tmp_path / "no_such_game.z8", max_steps=5)


@pytest.mark.cpu
@pytest.mark.parametrize("limit", [1, 5])
def test_step_limit(level1, game_cache, limit):
    """T0.7: "look" forever ends exactly at max_steps, and reset() restarts the count."""
    e = TextWorldEnv(game_cache(level1, level1.splits["train"].start), max_steps=limit)
    try:
        for _episode in range(2):  # second pass checks that reset() restarts the counter
            assert e.reset().done is False
            for _ in range(limit - 1):
                r = e.step("look")
                assert r.done is False, "ended before the step limit"
            r = e.step("look")
            assert r.done is True, f"not done after {limit} steps"
            assert r.info["won"] is False
    finally:
        close_quietly(e)


@pytest.mark.cpu
def test_walkthrough_wins_one_game(env):
    """Fast version of T0.6 on a single game."""
    r = env.reset()
    for cmd in r.info["policy_commands"]:
        assert r.done is False, "episode ended before the walkthrough finished"
        r = env.step(cmd)
    assert r.done is True
    assert r.info["won"] is True
    assert r.score == r.info["max_score"]


@pytest.mark.cpu
@pytest.mark.parametrize("template", ["{}", " {} ", "{}.", "look. {}", "look, {}", "look then {}", "look\n{}"])
def test_save_restore_blocked(level1, game_cache, tmp_path, monkeypatch, template):
    """One rollout cannot save its progress and have another rollout of the same game load it."""
    monkeypatch.chdir(tmp_path)  # the interpreter writes save files to the working directory
    path = game_cache(level1, level1.splits["train"].start)
    a, b = TextWorldEnv(path, max_steps=50), TextWorldEnv(path, max_steps=50)
    try:
        walkthrough = a.reset().info["policy_commands"]
        fresh = b.reset().info["policy_commands"]
        for cmd in walkthrough[:-1]:
            a.step(cmd)
        for word in ("save", "SAVE"):
            r = a.step(template.format(word))
            assert "not a verb" in r.observation
            assert r.done is False
        assert list(tmp_path.iterdir()) == []
        assert b.step(template.format("restore")).info["policy_commands"] == fresh
        assert a.step(walkthrough[-1]).info["won"] is True  # a's own game is undisturbed
    finally:
        close_quietly(a)
        close_quietly(b)


@pytest.mark.cpu
def test_blocked_command_uses_a_turn(level1, game_cache):
    e = TextWorldEnv(game_cache(level1, level1.splits["train"].start), max_steps=2)
    try:
        e.reset()
        assert e.step("save").done is False
        assert e.step("restore").done is True
    finally:
        close_quietly(e)


@pytest.mark.cpu
@pytest.mark.parametrize("command, blocked", [
    ("restart", True), ("quit", True), ("q", True), ("script on", True), ("transcript", True),
    ("look. q", True), ("open safe", False), ("open type Q safe", False), ("unlock safe with passkey", False), ("look", False),
])
def test_is_blocked(command, blocked):
    assert is_blocked(command) is blocked


@pytest.mark.slow
def test_walkthrough_wins(level1, game_cache):
    """T0.6: the walkthrough wins with full score on 20 generated games (about 1-2 minutes)."""
    start = level1.splits["train"].start
    failures = []
    for seed in range(start, start + 20):
        e = TextWorldEnv(game_cache(level1, seed), max_steps=level1.max_episode_steps)
        try:
            r = e.reset()
            for cmd in r.info["policy_commands"]:
                if r.done:
                    break
                r = e.step(cmd)
            if not (r.done and r.info["won"] and r.score == r.info["max_score"]):
                failures.append(seed)
        finally:
            close_quietly(e)
    assert not failures, f"walkthrough did not win on seeds {failures}"
