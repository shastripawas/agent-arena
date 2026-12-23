"""T4.4–T4.6: the clipped surrogate, plus diagnostics. Expected gradients worked by hand.

Notation: L = -sum_t m_t * min(r_t A_t, clip(r_t) A_t) / N, r_t = exp(new_t - old_t).
Where the unclipped term is the min, dL/dnew_t = -m_t * A_t * r_t / N; where the clipped
(constant) term is the min, dL/dnew_t = 0.
"""

import math

import pytest
import torch

from fagent.train.loss import clipped_surrogate, diagnostics

EPS = 0.2


def leaf(values):
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


@pytest.mark.cpu
def test_loss_matches_reinforce_at_ratio_one():
    """T4.4: new == old, A = [1, -0.5, 2], N = 3. r = 1 everywhere, so
    dL/dnew = -A / 3 = [-1/3, +1/6, -2/3], the same as the gradient of -mean(A * logp)."""
    new = leaf([math.log(0.5), math.log(0.2), math.log(0.9)])
    adv = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float64)
    mask = torch.ones(3)
    loss = clipped_surrogate(new, new.detach().clone(), adv, mask, EPS)
    loss.backward()
    assert new.grad.tolist() == pytest.approx([-1 / 3, 1 / 6, -2 / 3], abs=1e-12)

    ref_new = leaf(new.detach().tolist())
    (-(adv * ref_new).mean()).backward()  # the REINFORCE-with-baseline loss, written here independently
    assert new.grad.tolist() == pytest.approx(ref_new.grad.tolist(), abs=1e-12)
    # At r = 1 the loss value is -mean(A) = -(1 - 0.5 + 2) / 3 = -0.8333
    assert loss.item() == pytest.approx(-2.5 / 3, abs=1e-12)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "p_new, a, expected_grad",
    [
        # old p = 0.5 throughout; eps = 0.2; N = 1
        (0.65, +1.0, 0.0),   # r = 1.3 > 1.2, A > 0: clipped term 1.2 is the min -> zero gradient
        (0.65, -1.0, 1.3),   # r = 1.3, A < 0: unclipped -1.3 is the min -> grad = -A*r = +1.3
        (0.35, -1.0, 0.0),   # r = 0.7 < 0.8, A < 0: clipped -0.8 is the min -> zero gradient
        (0.35, +1.0, -0.7),  # r = 0.7, A > 0: unclipped 0.7 is the min -> grad = -A*r = -0.7
    ],
)
def test_clip_behaviour(p_new, a, expected_grad):
    """T4.5 (rows 1 and 2 are the plan's cases; rows 3 and 4 are the mirror image)."""
    new = leaf([math.log(p_new)])
    old = torch.tensor([math.log(0.5)], dtype=torch.float64)
    clipped_surrogate(new, old, torch.tensor([a], dtype=torch.float64), torch.ones(1), EPS).backward()
    assert new.grad.item() == pytest.approx(expected_grad, abs=1e-12)


@pytest.mark.cpu
def test_old_logp_gets_no_gradient():
    new = leaf([math.log(0.6)])
    old = leaf([math.log(0.5)])
    clipped_surrogate(new, old, torch.tensor([1.0], dtype=torch.float64), torch.ones(1), EPS).backward()
    assert old.grad is None or old.grad.abs().sum().item() == 0.0


@pytest.mark.cpu
def test_token_mask():
    """T4.6: a padded [2, 4] batch where mask marks generated tokens (5 of 8).
    Masked-out positions (prompt, observation, padding) get exactly zero gradient.
    r = 1 everywhere, so generated tokens get -A / 5: row 0 (A = 1) -> -0.2, row 1 (A = -2) -> +0.4."""
    new = leaf([[-1.0, -2.0, -0.5, -0.1], [-3.0, -0.7, -0.2, -9.0]])
    mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 0]], dtype=torch.bool)  # column 0 prompt, [1, 3] padding
    adv = torch.tensor([[1.0] * 4, [-2.0] * 4], dtype=torch.float64)
    clipped_surrogate(new, new.detach().clone(), adv, mask, EPS).backward()
    expected = [[0.0, -0.2, -0.2, -0.2], [0.0, 0.4, 0.4, 0.0]]
    assert new.grad.tolist() == [pytest.approx(row, abs=1e-12) for row in expected]


@pytest.mark.cpu
def test_padding_with_inf_logp_is_safe():
    """Padding positions may hold garbage (even -inf); the loss and gradient stay finite."""
    new = leaf([-0.5, float("-inf")])
    old = torch.tensor([-0.5, 0.0], dtype=torch.float64)
    loss = clipped_surrogate(new, old, torch.tensor([1.0, 1.0], dtype=torch.float64), torch.tensor([1, 0]), EPS)
    loss.backward()
    assert math.isfinite(loss.item()) and torch.isfinite(new.grad).all()


@pytest.mark.cpu
def test_micro_batches_sum_to_full_batch():
    """Token-level average over the whole batch: two micro-batches with n_tokens = total (5)
    give the same summed loss and gradients as one batch."""
    torch.manual_seed(0)
    new = leaf(torch.randn(5).tolist())
    old = (new.detach() + 0.1 * torch.randn(5, dtype=torch.float64))
    adv = torch.randn(5, dtype=torch.float64)
    full = clipped_surrogate(new, old, adv, torch.ones(5), EPS)
    g_full = torch.autograd.grad(full, new)[0]
    parts = clipped_surrogate(new[:2], old[:2], adv[:2], torch.ones(2), EPS, n_tokens=5) + clipped_surrogate(
        new[2:], old[2:], adv[2:], torch.ones(3), EPS, n_tokens=5
    )
    g_parts = torch.autograd.grad(parts, new)[0]
    assert parts.item() == pytest.approx(full.item(), abs=1e-12)
    assert g_parts.tolist() == pytest.approx(g_full.tolist(), abs=1e-12)


@pytest.mark.cpu
def test_shape_mismatch_and_empty_mask():
    x = torch.zeros(3)
    with pytest.raises(ValueError):
        clipped_surrogate(x, x, x, torch.ones(2), EPS)
    with pytest.raises(ValueError):
        clipped_surrogate(x, x, x, torch.zeros(3), EPS)


@pytest.mark.cpu
def test_diagnostics_values():
    """The four tokens of test_clip_behaviour (old p = 0.5), plus a padding token.
    clip_frac: rows 1 and 3 have their gradient clipped -> 2 / 4 = 0.5
    approx_kl: k(r) = (r - 1) - ln r; k(1.3) = 0.3 - 0.262364 = 0.037636; k(0.7) = -0.3 + 0.356675 = 0.056675
               mean = (2 * 0.037636 + 2 * 0.056675) / 4 = 0.047155
    ratio_mean = (1.3 + 1.3 + 0.7 + 0.7) / 4 = 1.0; ratio_max = 1.3"""
    old = torch.full((5,), math.log(0.5))
    new = torch.log(torch.tensor([0.65, 0.65, 0.35, 0.35, 0.99]))
    adv = torch.tensor([1.0, -1.0, -1.0, 1.0, 5.0])
    d = diagnostics(new, old, adv, torch.tensor([1, 1, 1, 1, 0]), EPS)
    assert d["clip_frac"] == pytest.approx(0.5)
    assert d["approx_kl"] == pytest.approx(0.047155, abs=1e-5)
    assert d["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert d["ratio_max"] == pytest.approx(1.3, abs=1e-6)
    assert d["n_tokens"] == 4


@pytest.mark.cpu
def test_diagnostics_at_ratio_one():
    x = torch.log(torch.tensor([0.1, 0.5, 0.9]))
    d = diagnostics(x, x.clone(), torch.tensor([1.0, -1.0, 0.0]), torch.ones(3), EPS)
    assert d["clip_frac"] == 0.0 and d["approx_kl"] == pytest.approx(0.0, abs=1e-7) and d["ratio_mean"] == pytest.approx(1.0)
