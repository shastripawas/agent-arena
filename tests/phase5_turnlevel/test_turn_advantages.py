"""T5.1-T5.6: reward-to-go and per-turn advantages. Expected values are worked out by hand."""

import pytest
import torch

from fagent.train.advantages import episode_advantages, returns_to_go, turn_advantages

pytestmark = pytest.mark.cpu


def adv(group, **kw):
    return [a.tolist() for a in turn_advantages(group, 0.1, **{"min_alive": 2, **kw})]


def test_reward_to_go():
    """T5.1"""
    assert returns_to_go([1 / 3, 0, 1 / 3, 0, 1 / 3], 1.0) == pytest.approx([1, 2 / 3, 2 / 3, 1 / 3, 1 / 3])


def test_discount():
    """T5.2"""
    assert returns_to_go([0, 0, 1], 0.5) == [0.25, 0.5, 1.0]
    assert returns_to_go([1, 2, 3], 0.0) == [1, 2, 3]
    assert returns_to_go([], 0.9) == []
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            returns_to_go([1], bad)


def test_two_turn_structure():
    """T5.3: the first turn sees both rewards, the second only its own."""
    a = adv([[1, 0], [0, 1]])
    assert [x[0] for x in a] == [0, 0]  # both still have 1 to come
    assert [x[1] for x in a] == pytest.approx([-1, 1])
    b = adv([[5, 0], [0, 1]])  # only a first-turn reward changed
    assert b[0][0] != a[0][0] and [x[1] for x in b] == [x[1] for x in a]
    c = adv([[1, 3], [0, 1]])  # a second-turn reward changed: both turns move
    assert c[0][0] != a[0][0] and c[0][1] != a[0][1]


def test_ragged_groups():
    """T5.4: a turn with one rollout left uses that rollout's episode advantage."""
    a = adv([[1], [0, 1], [0, 0, 0]])
    assert [len(x) for x in a] == [1, 2, 3]
    assert [x[0] for x in a] == pytest.approx([0.7071, 0.7071, -1.4142], abs=1e-4)
    assert [a[1][1], a[2][1]] == pytest.approx([1, -1])
    assert a[2][2] == pytest.approx(-1.4142, abs=1e-4)


def test_min_alive_sets_the_fallback():
    group = [[1], [0, 1], [0, 0, 0]]
    assert adv(group, min_alive=4) == [pytest.approx([x] * n) for x, n in
                                       zip(episode_advantages([1, 1, 0], 0.1).tolist(), (1, 2, 3))]
    assert adv(group, min_alive=1) == adv(group, min_alive=2)  # one rollout alone is never compared


def test_leave_one_out():
    """T5.5: baselines 0 for the winner and 1/3 for the others; std = sqrt(3)/4 over all four."""
    a = adv([[1], [0], [0], [0]], leave_one_out=True)
    assert [x[0] for x in a] == pytest.approx([2.3094, -0.7698, -0.7698, -0.7698], abs=1e-4)


@pytest.mark.parametrize("returns", [[1.0, 0.6, 0.2, 0.0], [1.0, 1.0, 1.0], [0.96, 1.0, 1.0, 1.0], [0.5]])
def test_mode_switch_equivalence(returns):
    """T5.6: one-turn episodes give option A's advantages."""
    assert [x[0] for x in adv([[r] for r in returns])] == episode_advantages(returns, 0.1).tolist()


def test_no_gradient_no_nan():
    out = turn_advantages([[torch.tensor(0.3, requires_grad=True).item(), 0], [0, 0], [0], [0]], 0.1)
    assert all(not a.requires_grad and a.dtype == torch.float32 and torch.isfinite(a).all() for a in out)


def test_past_reward_does_not_reach_later_turns():
    """The point of option C: a rollout that scored early and then stalled is blamed only afterwards."""
    a = adv([[0.5, 0.5], [0.5, 0.5], [0.5, 0], [0, 0]], min_alive=4)
    whole = episode_advantages([1, 1, 0.5, 0], 0.1).tolist()
    assert [x[0] for x in a] == pytest.approx(whole)
    assert [x[1] for x in a] == pytest.approx([1, 1, -1, -1]) and a[2][1] < whole[2]


def test_bad_input():
    for group in ([], [[1], []]):
        with pytest.raises(ValueError):
            turn_advantages(group, 0.1)
    with pytest.raises(ValueError):
        turn_advantages([[1]], 0.1, min_alive=0)
