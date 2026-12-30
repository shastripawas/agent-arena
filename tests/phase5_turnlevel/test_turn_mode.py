"""T5.7: the training loop with advantage_mode "turn", and the config switch."""

from dataclasses import replace

import pytest
import yaml

from fagent.train.grpo import episodes_to_items, train
from fagent.utils.config import config_dir, load_train, train_from_dict
from tests.phase4_grpo.test_grpo import _episode
from tests.phase4_grpo.test_resume import Killed, _cfg, _rows, _setup

pytestmark = pytest.mark.cpu


def _group(seed, rewards):
    eps = []
    for r, rs in enumerate(rewards):
        e = _episode(seed, r, sum(rs), len(rs))
        for t, x in zip(e.turns, rs):
            t.reward = x
        eps.append(e)
    return eps


def _advs(groups, mode):
    items, advs = episodes_to_items(groups, 0.1, encode=lambda m: [1], mode=mode, min_alive=2)
    return [it.adv for it in items], advs


def test_each_turn_gets_its_own_advantage():
    groups = [_group(1, [[1, 0], [0, 1]]), _group(2, [[1, 0], [1, 0]])]
    got, advs = _advs(groups, "turn")
    assert got == pytest.approx([0, -1, 0, 1])  # the second group is all equal: dropped
    assert [len(a) for a in advs] == [4, 4] and not any(advs[1])
    # Option A sees equal returns in both groups, so it learns nothing here.
    assert _advs(groups, "episode") == ([], [[0, 0], [0, 0]])


def test_one_turn_episodes_train_the_same_in_both_modes():
    groups = [_group(1, [[1], [0], [0.5]])]
    assert _advs(groups, "turn")[0] == _advs(groups, "episode")[0]


def test_bad_mode_and_missing_reward():
    with pytest.raises(ValueError):
        _advs([_group(1, [[1], [0]])], "token")
    group = _group(1, [[1], [0]])
    group[0].turns[0].reward = None
    with pytest.raises(ValueError):
        _advs([group], "turn")


def test_config_switch():
    assert load_train().advantage_mode == "episode"  # option A stays the default
    d = yaml.safe_load((config_dir() / "train_grpo.yaml").read_text())
    c = train_from_dict(d | {"advantage_mode": "turn", "gamma": 0.9, "leave_one_out": True, "min_alive": 3})
    assert (c.advantage_mode, c.gamma, c.leave_one_out, c.min_alive) == ("turn", 0.9, True, 3)
    for bad in ({"advantage_mode": "C"}, {"gamma": 1.5}, {"min_alive": 0}):
        with pytest.raises(ValueError):
            train_from_dict(d | bad)


def test_train_and_resume_in_turn_mode(tiny_cfg, level1, game_cache, tmp_path):
    """T4.9 in turn mode; also shows the switch reaches training, because the numbers differ from option A."""
    tr, va = level1.splits["train"].start, level1.splits["val"].start
    games = [(s, game_cache(level1, s)) for s in (tr, tr + 1, tr + 2)]
    val = [(va, game_cache(level1, va))]
    turn = replace(_cfg(), advantage_mode="turn", total_batches=3)

    train(turn, _setup(tiny_cfg, games, val), tmp_path / "straight")

    def kill(b):
        if b == 3:
            raise Killed

    with pytest.raises(Killed):
        train(turn, _setup(tiny_cfg, games, val), tmp_path / "killed", on_batch_end=kill)
    train(turn, _setup(tiny_cfg, games, val), tmp_path / "killed")
    assert _rows(tmp_path / "killed") == _rows(tmp_path / "straight")

    train(replace(turn, advantage_mode="episode"), _setup(tiny_cfg, games, val), tmp_path / "a")
    assert _rows(tmp_path / "a") != _rows(tmp_path / "straight")
