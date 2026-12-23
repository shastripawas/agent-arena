"""T4.1–T4.3: episode-level group-normalised advantages. Expected values worked by hand."""

import math

import pytest
import torch

from fagent.train.advantages import episode_advantages


@pytest.mark.cpu
def test_advantage_worked_example():
    """T4.1: returns [1.0, 0.6, 0.2, 0.0].
    mean = 1.8 / 4 = 0.45; deviations [0.55, 0.15, -0.25, -0.45]
    population variance = (0.3025 + 0.0225 + 0.0625 + 0.2025) / 4 = 0.59 / 4 = 0.1475; std = 0.38406
    A = deviation / 0.38406 = [1.4321, 0.3906, -0.6509, -1.1717]  (floor 0.1 does not bind)."""
    a = episode_advantages([1.0, 0.6, 0.2, 0.0], std_floor=0.1)
    assert a.dtype == torch.float32 and a.shape == (4,)
    assert a.tolist() == pytest.approx([1.4321, 0.3906, -0.6509, -1.1717], abs=1e-3)


@pytest.mark.cpu
def test_advantage_uses_population_std():
    """Sample std (divide by 3) would give std 0.44347 and A[0] = 0.55 / 0.44347 = 1.240, not 1.432."""
    a = episode_advantages([1.0, 0.6, 0.2, 0.0], std_floor=0.1)
    assert a[0].item() == pytest.approx(1.4321, abs=1e-3)


@pytest.mark.cpu
def test_std_floor_binds_on_penalty_only_group():
    """7 clean wins (1.0) and one win with an invalid turn (0.98).
    mean = 7.98 / 8 = 0.9975; deviations +0.0025 (x7) and -0.0175.
    variance = (7 * 0.0025^2 + 0.0175^2) / 8 = (0.00004375 + 0.00030625) / 8 = 0.00004375; std = 0.006614 < 0.1
    -> divide by the floor: A = +0.025 (x7) and -0.175. (Without the floor: -2.65.)"""
    a = episode_advantages([1.0] * 7 + [0.98], std_floor=0.1)
    assert a.tolist() == pytest.approx([0.025] * 7 + [-0.175], abs=1e-6)


@pytest.mark.cpu
@pytest.mark.parametrize("returns", [[0.3] * 8, [1.0] * 8, [0.0] * 8, [-0.02] * 5, [0.7]])
def test_zero_variance_group(returns):
    """T4.2: equal returns (and G = 1) give exactly zero, no NaN or inf."""
    a = episode_advantages(returns, std_floor=0.1)
    assert torch.isfinite(a).all()
    assert a.tolist() == [0.0] * len(returns)


@pytest.mark.cpu
def test_advantages_detached():
    """T4.3: advantages carry no gradient, even from returns that require grad."""
    r = torch.tensor([1.0, 0.0, 0.5], requires_grad=True)
    a = episode_advantages(r, std_floor=0.1)
    assert not a.requires_grad and a.grad_fn is None


@pytest.mark.cpu
def test_advantages_zero_mean_unit_std():
    """When the floor does not bind, advantages have mean 0 and population std 1 (by construction)."""
    a = episode_advantages([0.0, 1.0, 1.0, 0.0, 1.0, -0.04, 1.0, 0.98], std_floor=0.1).double()
    assert a.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert a.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.cpu
@pytest.mark.parametrize("bad", [[], [[1.0, 0.0]]])
def test_bad_shapes(bad):
    with pytest.raises(ValueError):
        episode_advantages(bad, std_floor=0.1)


@pytest.mark.cpu
@pytest.mark.parametrize("floor", [0.0, -0.1])
def test_floor_must_be_positive(floor):
    with pytest.raises(ValueError):
        episode_advantages([1.0, 0.0], std_floor=floor)
