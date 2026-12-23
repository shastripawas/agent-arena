"""Advantages: how much better each rollout did than its siblings on the same game.

Phase 4 (option A) gives one number per episode, the group-normalised return, and applies it to
every generated token of that episode. Phase 5 adds per-turn advantages in this same module.
"""

from __future__ import annotations

from typing import Sequence

import torch


def episode_advantages(returns: Sequence[float] | torch.Tensor, std_floor: float) -> torch.Tensor:
    """Group-normalised returns for ONE group (all G rollouts of one game).

    Contract
    - A_i = (R_i - mean(R)) / max(std(R), std_floor), with the POPULATION std (divide by G).
    - If all returns are equal, every A_i is exactly 0.0 (no NaN or inf), whatever the floor.
    - The result carries no gradient (advantages are fixed weights in the loss) and is float32.
    - Normalisation is within this group only; never across a whole batch of games.

    Inputs / outputs
    - returns: the G episode returns (list of floats or a 1-D tensor).
    - std_floor: > 0 (DECISIONS.md 2026-12-22: 0.1). ValueError if <= 0.
    - returns: tensor of shape [G].

    Edge cases to handle
    - G = 1 (gives [0.0]); empty input (ValueError); a 2-D tensor (ValueError).

    Tests: T4.1, T4.2, T4.3 (tests/phase4_grpo/test_advantages.py)
    Stuck? Ask the mentor: "stuck episode_advantages". Resources: GRPO-PAPER, GRPO-TRL, DRGRPO
    """
    # MENTOR-WRITTEN (understanding mode)
    if not std_floor > 0:
        raise ValueError(f"std_floor must be > 0, got {std_floor}")
    r = torch.as_tensor(returns).detach().to(torch.float64)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {tuple(r.shape)}")
    if r.numel() == 0:
        raise ValueError("returns is empty")
    if torch.all(r == r[0]):
        # Exact zeros: the mean of equal floats can differ from them in the last bit.
        return torch.zeros(r.numel(), dtype=torch.float32)
    std = r.std(unbiased=False)  # population std, as in GRPO
    adv = (r - r.mean()) / torch.clamp(std, min=std_floor)
    return adv.to(torch.float32)
