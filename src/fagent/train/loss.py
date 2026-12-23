"""The GRPO loss: PPO's clipped surrogate on generated tokens, averaged over tokens.

Inputs are per-token tensors of any matching shape (typically a padded [B, L] micro-batch) with a
mask that is 1 on generated tokens and 0 on prompt, observation and padding tokens.
"""

from __future__ import annotations

import torch


def _check(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor) -> None:
    shapes = {tuple(t.shape) for t in (new_logp, old_logp, adv, mask)}
    if len(shapes) != 1:
        raise ValueError(f"new_logp, old_logp, adv and mask must share one shape, got {shapes}")


def clipped_surrogate(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    n_tokens: int | None = None,
) -> torch.Tensor:
    """Per-token clipped objective, negated for minimisation, summed over masked tokens / n_tokens.

    Contract
    - ratio = exp(new_logp - old_logp); per token: min(ratio * adv, clip(ratio, 1-clip, 1+clip) * adv).
    - Loss = -(sum of that over tokens where mask is 1) / n_tokens.
    - n_tokens defaults to mask.sum(). Pass the WHOLE batch's generated-token count when the batch is
      split into micro-batches, so the summed micro-batch losses equal the full-batch loss
      (token-level average over the batch, TG §12).
    - Gradient flows only into new_logp: old_logp and adv are treated as constants.
    - Tokens with mask 0 get exactly zero gradient.
    - At ratio 1 the gradient equals that of -sum(mask * adv * new_logp) / n_tokens (T4.4).

    Inputs / outputs
    - new_logp: log-probs under the current weights (with gradient).
    - old_logp: log-probs stored at rollout time.
    - adv: the advantage of each token (in option A, its episode's advantage).
    - mask: 1/0 or bool, same shape.
    - returns: scalar tensor.

    Edge cases to handle
    - Shape mismatch (ValueError); n_tokens < 1 or no masked tokens (ValueError).

    Tests: T4.4, T4.5, T4.6 (tests/phase4_grpo/test_loss.py)
    Stuck? Ask the mentor: "stuck clipped_surrogate". Resources: PPO-PAPER, PPO-37, SPINUP-PG, GUIDE-TECH
    """
    # MENTOR-WRITTEN (understanding mode)
    _check(new_logp, old_logp, adv, mask)
    m = mask.to(new_logp.dtype)
    denom = int(m.sum().item()) if n_tokens is None else n_tokens
    if denom < 1:
        raise ValueError("no generated tokens to average over")
    old = old_logp.detach().to(new_logp.dtype)
    a = adv.detach().to(new_logp.dtype)
    # Masked positions get log-ratio 0 so padding never produces inf * 0 = NaN.
    log_ratio = torch.where(m.bool(), new_logp - old, torch.zeros_like(new_logp))
    ratio = torch.exp(log_ratio)
    surrogate = torch.minimum(ratio * a, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a)
    return -(surrogate * m).sum() / denom


@torch.no_grad()
def diagnostics(
    new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, clip: float
) -> dict:
    """Clip fraction, approximate KL and ratio statistics over masked tokens (PPO-37).

    Contract
    - clip_frac: share of masked tokens whose gradient the clip has switched off:
      (adv > 0 and ratio > 1+clip) or (adv < 0 and ratio < 1-clip).
    - approx_kl: mean over masked tokens of (ratio - 1) - log(ratio). An estimate of
      KL(old || new) from tokens sampled under old; always >= 0, and 0 at ratio 1.
    - ratio_mean, ratio_max: over masked tokens. On the first update of a batch these should be
      about 1 (stored rollout log-probs match training log-probs, T2.3); if not, look there first.
    - n_tokens: number of masked tokens. Values are Python floats.

    Tests: tests/phase4_grpo/test_loss.py (diagnostics)
    Resources: PPO-37
    """
    # MENTOR-WRITTEN (understanding mode)
    _check(new_logp, old_logp, adv, mask)
    sel = mask.bool()
    if not sel.any():
        raise ValueError("no generated tokens")
    lr = (new_logp.float() - old_logp.float())[sel]
    r = torch.exp(lr)
    a = adv.float()[sel]
    clipped = ((a > 0) & (r > 1 + clip)) | ((a < 0) & (r < 1 - clip))
    return {
        "clip_frac": clipped.float().mean().item(),
        "approx_kl": ((r - 1) - lr).mean().item(),
        "ratio_mean": r.mean().item(),
        "ratio_max": r.max().item(),
        "n_tokens": int(sel.sum().item()),
    }
