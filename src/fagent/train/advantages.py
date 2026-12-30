"""Advantages: how much better each rollout did than its siblings on the same game.

Phase 4 (option A) gives one number per episode, the group-normalised return, and applies it to
every generated token of that episode. Phase 5 (option C) gives one number per turn: the reward still to
come from that turn, compared with the group's other rollouts at the same turn.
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


def returns_to_go(rewards: Sequence[float], gamma: float) -> list[float]:
    """Discounted sum of this and all later rewards, for each turn of ONE episode.

    Contract
    - G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ... Same length and order as `rewards`.
    - gamma = 1: plain sums; the first entry is then the episode return.
    - gamma outside [0, 1] raises ValueError. Empty input gives [].

    Tests: T5.1, T5.2 (tests/phase5_turnlevel/test_turn_advantages.py)
    """
    # MENTOR-WRITTEN (understanding mode)
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    out: list[float] = []
    ahead = 0.0
    for r in reversed(rewards):  # backwards: each turn adds its reward to the discounted future
        ahead = r + gamma * ahead
        out.append(ahead)
    return out[::-1]


def turn_advantages(
    group: Sequence[Sequence[float]], std_floor: float, gamma: float = 1.0,
    leave_one_out: bool = False, min_alive: int = 4,
) -> list[torch.Tensor]:
    """Per-turn advantages for ONE group (all G rollouts of one game), option C.

    Contract
    - group[i][t] is rollout i's reward on turn t; rollouts may differ in length.
    - At each turn index, the returns-to-go of the rollouts still running are normalised among
      themselves exactly as episode_advantages does (population std, floor, equal values give 0).
    - leave_one_out: rollout i's baseline is the mean of the OTHER running rollouts; the std still
      covers all of them.
    - Fewer than min_alive rollouts running (never fewer than 2): the comparison means little, so the
      turn gets its rollout's episode_advantages value, computed from undiscounted returns.
    - Returns one float32 tensor per rollout, one entry per turn, without gradient. For one-turn
      episodes (leave_one_out off) this equals episode_advantages.

    Tests: T5.3-T5.6 (tests/phase5_turnlevel/test_turn_advantages.py)
    """
    # MENTOR-WRITTEN (understanding mode)
    if min_alive < 1:
        raise ValueError(f"min_alive must be >= 1, got {min_alive}")
    if any(len(r) == 0 for r in group):
        raise ValueError("every rollout needs at least one turn")
    whole = episode_advantages([sum(r) for r in group], std_floor)  # also checks std_floor and empty input
    togo = [returns_to_go(r, gamma) for r in group]
    out = [torch.empty(len(r), dtype=torch.float32) for r in group]
    for t in range(max(len(r) for r in group)):
        alive = [i for i, r in enumerate(group) if len(r) > t]
        n = len(alive)
        if n < max(2, min_alive):
            for i in alive:
                out[i][t] = whole[i]
            continue
        adv = episode_advantages([togo[i][t] for i in alive], std_floor)
        if leave_one_out:
            # x - mean(others) = (x - mean(all)) * n / (n - 1), so only the scale changes.
            adv = adv * (n / (n - 1))
        for i, a in zip(alive, adv):
            out[i][t] = a
    return out
