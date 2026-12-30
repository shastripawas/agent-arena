"""The GRPO training loop (Phase 4, option A): rollouts, episode advantages, clipped update, repeat.

One step = one rollout batch: K games x G rollouts played with gradients off, advantages per group,
then `minibatches` optimiser steps over the batch (token-level average, PPO clip), diagnostics,
periodic validation and checkpoints. Only the LoRA adapter is trained.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from fagent.eval.metrics import summarise
from fagent.eval.signal import group_signal
from fagent.rollout.batched import play_groups
from fagent.rollout.runner import RolloutConfig
from fagent.rollout.schema import EpisodeRecord
from fagent.train.advantages import episode_advantages, turn_advantages
from fagent.train.checkpoint import load_checkpoint, save_checkpoint
from fagent.train.loss import clipped_surrogate, diagnostics
from fagent.utils.config import TrainConfig


@dataclass
class TurnItem:
    """One generated reply as training data: its exact prompt ids, reply ids and advantage."""

    prompt_ids: list[int]
    action_ids: list[int]
    adv: float
    group: int  # index of its game group in the batch (minibatches split by whole groups)
    old_logp: torch.Tensor | None = None  # filled before the update (log-probs under θ_old)

    @property
    def length(self) -> int:
        return len(self.prompt_ids) + len(self.action_ids)


def episodes_to_items(
    groups: list[list[EpisodeRecord]], std_floor: float, encode: Callable, mode: str = "episode",
    gamma: float = 1.0, leave_one_out: bool = False, min_alive: int = 4,
) -> tuple[list[TurnItem], list[list[float]]]:
    """Advantages per group, then one TurnItem per turn with a non-empty reply.

    Contract
    - Episode return = total_reward (ValueError if None). A_i from episode_advantages per group.
    - mode "episode" (option A): every turn of episode i gets A_i. mode "turn" (option C): each turn gets
      its own value from turn_advantages, computed from the turn rewards (ValueError if one is None).
    - Turns with no generated tokens are skipped.
    - Groups whose advantages are all zero contribute no items (their gradient would be zero).
    - prompt_ids = encode(turn.prompt), the exact ids the policy saw.
    - Returns (items, advantages per group: one per episode, or in "turn" mode one per turn, flattened).

    Tests: test_grpo.py::test_episodes_to_items
    """
    # MENTOR-WRITTEN (understanding mode)
    items: list[TurnItem] = []
    all_adv: list[list[float]] = []
    for g, group in enumerate(groups):
        if any(e.total_reward is None for e in group):
            raise ValueError("episodes need total_reward (RolloutConfig.reward must be set)")
        if mode == "episode":
            adv = episode_advantages([e.total_reward for e in group], std_floor).tolist()
            all_adv.append(adv)
            per_turn = [[a] * len(e.turns) for e, a in zip(group, adv)]
        elif mode == "turn":
            if any(t.reward is None for e in group for t in e.turns):
                raise ValueError("turn mode needs a reward on every turn")
            rewards = [[t.reward for t in e.turns] for e in group]
            per_turn = [a.tolist() for a in turn_advantages(rewards, std_floor, gamma, leave_one_out, min_alive)]
            all_adv.append([a for ep_adv in per_turn for a in ep_adv])
        else:
            raise ValueError(f"unknown advantage mode {mode!r}")
        if all(a == 0.0 for a in all_adv[-1]):
            continue
        for ep, ep_adv in zip(group, per_turn):
            for t, a in zip(ep.turns, ep_adv):
                if t.action_token_ids:
                    items.append(TurnItem(list(encode(t.prompt)), list(t.action_token_ids), a, g))
    return items, all_adv


def pack_micro_batches(items: list[TurnItem], max_tokens: int) -> list[list[int]]:
    """Group item indices so each micro-batch's padded size (count x longest) stays <= max_tokens.

    Contract
    - Every index appears exactly once. Items are sorted by length first (less padding).
    - An item longer than max_tokens on its own gets a micro-batch to itself.

    Tests: test_grpo.py::test_pack_micro_batches
    """
    # MENTOR-WRITTEN (understanding mode)
    order = sorted(range(len(items)), key=lambda i: items[i].length)
    batches: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        longest = items[i].length  # sorted ascending: the newest item is the longest
        if cur and (len(cur) + 1) * longest > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def score_items(model: nn.Module, items: list[TurnItem], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob of every reply token, for a batch of items, in ONE forward pass.

    Contract
    - Sequences are prompt + reply, LEFT-padded, so all replies end at the last position and only
      the last (longest reply + 1) positions' logits are computed (logits_to_keep): memory.
    - Returns (logp [B, A], mask [B, A]) with A = longest reply; row i's reply occupies its last
      len(action_ids) columns, where mask is 1. Equals action_logprobs per item (test).
    - Differentiable when gradients are enabled. Log-softmax in float32.

    Tests: test_grpo.py::test_score_items_matches_action_logprobs
    """
    # MENTOR-WRITTEN (understanding mode)
    device = next(model.parameters()).device
    seqs = [it.prompt_ids + it.action_ids for it in items]
    A = max(len(it.action_ids) for it in items)
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), T), dtype=torch.long)
    mask = torch.zeros((len(seqs), A), dtype=torch.bool)
    for i, (s, it) in enumerate(zip(seqs, items)):
        ids[i, T - len(s):] = torch.tensor(s)
        attn[i, T - len(s):] = 1
        mask[i, A - len(it.action_ids):] = True
    ids, attn, mask = ids.to(device), attn.to(device), mask.to(device)
    # Logit at position p predicts token p+1: the A reply tokens (last A positions) are predicted by
    # positions T-A-1 .. T-2, i.e. the last A+1 logits minus the final one.
    logits = model(input_ids=ids, attention_mask=attn, logits_to_keep=A + 1).logits[:, :-1]
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, -A:].unsqueeze(-1)).squeeze(-1)
    return logp, mask


def _old_tensor(items: list[TurnItem], A: int, device) -> torch.Tensor:
    old = torch.zeros((len(items), A), dtype=torch.float32, device=device)
    for i, it in enumerate(items):
        old[i, A - len(it.action_ids):] = it.old_logp.to(device)
    return old


def update(
    model: nn.Module, optimiser: torch.optim.Optimizer, items: list[TurnItem], cfg: TrainConfig, pad_id: int
) -> dict:
    """The optimisation part of a step: cfg.epochs passes, each split into cfg.minibatches optimiser steps.

    Contract
    - Minibatches are made of whole groups (item.group); one optimiser step per minibatch, with the
      loss averaged over that minibatch's generated tokens (clipped_surrogate's n_tokens), gradients
      accumulated over micro-batches of <= cfg.micro_batch_tokens padded tokens, gradient norm
      clipped to cfg.max_grad_norm.
    - Old log-probs are those of the weights BEFORE the first optimiser step: taken from the first
      minibatch's own forward pass (detached), and from one no-grad pass for every other item.
      So the first minibatch has ratio exactly 1.
    - Returns averaged diagnostics (loss, clip_frac, approx_kl, ratio_mean, ratio_max, grad_norm,
      n_updates, n_tokens). With no items, does nothing and returns n_updates 0.

    Tests: T4.7, T4.8 (test_grpo.py)
    """
    # MENTOR-WRITTEN (understanding mode)
    if not items:
        return {"n_updates": 0, "n_tokens": 0}
    params = [p for p in model.parameters() if p.requires_grad]
    groups = sorted({it.group for it in items})
    n_mb = min(cfg.minibatches, len(groups))
    chunks = [groups[k::n_mb] for k in range(n_mb)]  # interleaved: each minibatch gets a mix of games
    minibatches = [[i for i, it in enumerate(items) if it.group in set(c)] for c in chunks]

    # Old log-probs for every item outside the first minibatch: one no-grad pass now, before any step.
    # Packed exactly as the update pass packs them (same padding), so bf16 rounding cannot make the
    # ratio differ from 1 for reasons other than the weights having moved.
    with torch.no_grad():
        for mb_idx in minibatches[1:]:
            mb_items = [items[i] for i in mb_idx]
            for micro in pack_micro_batches(mb_items, cfg.micro_batch_tokens):
                sub = [mb_items[j] for j in micro]
                logp, mask = score_items(model, sub, pad_id)
                for k, it in enumerate(sub):
                    it.old_logp = logp[k, mask[k]].detach().cpu()

    stats: list[dict] = []
    for _ in range(cfg.epochs):
        for mb_idx in minibatches:
            mb_items = [items[i] for i in mb_idx]
            n_tokens = sum(len(it.action_ids) for it in mb_items)
            optimiser.zero_grad(set_to_none=True)
            loss_sum, diag_rows = 0.0, []
            for micro in pack_micro_batches(mb_items, cfg.micro_batch_tokens):
                sub = [mb_items[j] for j in micro]
                logp, mask = score_items(model, sub, pad_id)
                for k, it in enumerate(sub):
                    if it.old_logp is None:  # first minibatch, first pass: θ_old = current weights
                        it.old_logp = logp[k, mask[k]].detach().cpu()
                old = _old_tensor(sub, logp.shape[1], logp.device)
                adv = torch.tensor([it.adv for it in sub], device=logp.device).unsqueeze(1).expand_as(logp)
                loss = clipped_surrogate(logp, old, adv, mask, cfg.clip_eps, n_tokens=n_tokens)
                loss.backward()
                loss_sum += loss.item()
                d = diagnostics(logp.detach(), old, adv, mask, cfg.clip_eps)
                diag_rows.append(d)
                del logp, loss
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
            tot = sum(d["n_tokens"] for d in diag_rows)
            stats.append({
                "loss": loss_sum,
                "clip_frac": sum(d["clip_frac"] * d["n_tokens"] for d in diag_rows) / tot,
                "approx_kl": sum(d["approx_kl"] * d["n_tokens"] for d in diag_rows) / tot,
                "ratio_mean": sum(d["ratio_mean"] * d["n_tokens"] for d in diag_rows) / tot,
                "ratio_max": max(d["ratio_max"] for d in diag_rows),
                "grad_norm": grad_norm,
            })
    out = {k: sum(s[k] for s in stats) / len(stats) for k in ("loss", "clip_frac", "approx_kl", "ratio_mean", "grad_norm")}
    out["ratio_max"] = max(s["ratio_max"] for s in stats)
    out["first_ratio_mean"] = stats[0]["ratio_mean"]  # should be ~1.0
    out["last_clip_frac"] = stats[-1]["clip_frac"]  # the minibatch that is most off-policy
    out["n_updates"] = len(stats)
    out["n_tokens"] = sum(len(it.action_ids) for it in items)
    return out


def games_for_batch(train_games: list[tuple[int, Path]], k: int, seed: int, batch: int) -> list[tuple[int, Path]]:
    """The K games of rollout batch `batch` (1-based): a pure function of (seed, batch).

    Contract: no repeats within a batch; same inputs give the same games, so a resumed run and
    Phase 5 can replay the exact training-game sequence without saved state. ValueError if k is
    larger than the number of train games.
    """
    # MENTOR-WRITTEN (understanding mode)
    if k > len(train_games):
        raise ValueError(f"games_per_step {k} > {len(train_games)} train games")
    return random.Random(f"grpo-{seed}-{batch}").sample(train_games, k)


@dataclass
class GrpoSetup:
    """Everything train() needs that is not a tunable setting (built by scripts/train_grpo.py or tests)."""

    model: nn.Module
    tokenizer: object
    policy: object  # LLMPolicy (or a test double with .model, .tokenizer, .cfg, .encode_prompt)
    train_games: list[tuple[int, Path]]
    val_games: list[tuple[int, Path]]
    train_rollout: RolloutConfig  # max_turns 30
    val_rollout: RolloutConfig  # max_turns 50
    env_max_steps: int  # TextWorld step limit (>= both turn caps)
    val_max_new_tokens: int  # 256, as in the reference evaluation


def penalised_turns(episodes: list[EpisodeRecord], penalty: float) -> list[dict]:
    """One row per turn that earned the invalid penalty, for invalid.jsonl.

    Contract
    - "reason" is "no_command" (the reply had no COMMAND: line) or "offlist" (the command was not one
      of the valid commands offered). The record does not store the offered list, so off-list turns
      are recognised by their reward being below the turn's score gain; with penalty 0 none are found.

    Tests: test_grpo.py::test_penalised_turns
    """
    rows = []
    for e in episodes:
        prev = 0
        for t in e.turns:
            gain = (t.score - prev) / t.max_score
            prev = t.score
            if t.command is None:
                reason = "no_command"
            elif penalty > 0 and t.reward is not None and t.reward < gain - penalty / 2:
                reason = "offlist"
            else:
                continue
            rows.append({
                "game_seed": t.game_seed, "rollout": t.rollout, "turn": t.turn, "reason": reason,
                "command": t.command, "model_output": t.model_output, "n_tokens": len(t.action_token_ids),
            })
    return rows


def progress_line(row: dict, total: int) -> str:
    """One line of terminal output for a metrics row (training batch or validation)."""
    if row["kind"] == "val":
        return f"    VAL batch {row['batch']}: win {row['win_rate']:.3f}  no-command {row['invalid_rate']:.3f}"
    return (
        f"batch {row['batch']:>3}/{total}  return {row['mean_return']:.3f}  win {row['win_rate']:.2f}  "
        f"no-command {row['invalid_rate']:.3f}  off-list {row['offlist_rate']:.3f}  "
        f"ratio1 {row.get('upd_first_ratio_mean', 1.0):.4f}  kl {row.get('upd_approx_kl', 0.0):.4f}  "
        f"gnorm {row.get('upd_grad_norm', 0.0):.2f}  rollout {row['rollout_s']:.0f}s  update {row['update_s']:.0f}s"
    )


def train_step(
    setup: GrpoSetup, optimiser: torch.optim.Optimizer, games: list[tuple[int, Path]], cfg: TrainConfig,
    invalid_log: list[dict] | None = None,
) -> dict:
    """One rollout batch and its update. Returns the batch's metrics.

    Contract
    - Rollouts: play_groups with cfg.group_size, cfg.gen_batch, cfg.max_new_tokens, gradients off.
    - Frees the generation cache before the update (CUDA only).
    - If invalid_log is given, penalised_turns() rows for this batch are appended to it.
    - Metrics: mean_return, win_rate, invalid_rate (replies with no COMMAND: line only), offlist_rate
      (commands penalised for not being on the offered list), mean_turns, mean_reply_tokens, token_nll (mean
      -log p of generated tokens under θ_old: an estimate of the policy's per-token entropy),
      frac_zero_variance, frac_penalty_only, plus update()'s diagnostics and timings.

    Tests: T4.9 runs it end to end on a tiny model.
    """
    # MENTOR-WRITTEN (understanding mode)
    model = setup.model
    model.eval()  # no dropout anywhere: rollouts and re-scoring see the same function
    t0 = time.perf_counter()
    with torch.no_grad():
        groups = play_groups(
            setup.policy, games, cfg.group_size, setup.train_rollout, setup.env_max_steps,
            gen_batch=cfg.gen_batch, max_new_tokens=cfg.max_new_tokens,
        )
    t_roll = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    encode = setup.policy.encode_prompt
    items, advs = episodes_to_items(
        groups, cfg.std_floor, lambda m: encode(m).tolist(), cfg.advantage_mode, cfg.gamma, cfg.leave_one_out, cfg.min_alive,
    )
    t1 = time.perf_counter()
    upd = update(model, optimiser, items, cfg, setup.tokenizer.pad_token_id)
    t_upd = time.perf_counter() - t1

    episodes = [e for g in groups for e in g]
    m = summarise(episodes)
    sig = group_signal(episodes)
    turns = [t for e in episodes for t in e.turns]
    olds = [it.old_logp for it in items if it.old_logp is not None]
    reward_cfg = setup.train_rollout.reward
    penalised = penalised_turns(episodes, reward_cfg.invalid_penalty if reward_cfg else 0.0)
    if invalid_log is not None:
        invalid_log.extend(penalised)
    return {
        "mean_return": sum(e.total_reward for e in episodes) / len(episodes),
        "win_rate": m["win_rate"],
        "invalid_rate": m["invalid_rate"],
        "offlist_rate": sum(r["reason"] == "offlist" for r in penalised) / max(1, len(turns)),
        "mean_turns": sum(e.num_turns for e in episodes) / len(episodes),
        "mean_reply_tokens": sum(len(t.action_token_ids) for t in turns) / max(1, len(turns)),
        "token_nll": (torch.cat(olds).mean().neg().item() if olds else None),
        "frac_zero_variance": sum(all(a == 0.0 for a in g) for g in advs) / len(advs),
        "frac_penalty_only": sig["frac_signal_from_penalty_only"],
        "n_items": len(items),
        **{f"upd_{k}": v for k, v in upd.items()},
        "rollout_s": round(t_roll, 1),
        "update_s": round(t_upd, 1),
    }


def evaluate(setup: GrpoSetup, games: list[tuple[int, Path]], gen_batch: int) -> dict:
    """One rollout per game at the evaluation settings (val cap, val max_new_tokens): summarise()."""
    # MENTOR-WRITTEN (understanding mode)
    setup.model.eval()
    with torch.no_grad():
        groups = play_groups(setup.policy, games, 1, setup.val_rollout, setup.env_max_steps,
                             gen_batch=gen_batch, max_new_tokens=setup.val_max_new_tokens)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summarise([g[0] for g in groups])


def _append(path: Path, *rows: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows))


def _truncate_metrics(path: Path, last_batch: int) -> None:
    """Keep only lines up to the checkpointed batch, so a resumed run never duplicates a batch."""
    if not path.exists():
        return
    keep = [ln for ln in path.read_text().splitlines() if ln.strip() and json.loads(ln)["batch"] <= last_batch]
    path.write_text("".join(ln + "\n" for ln in keep))


def train(cfg: TrainConfig, setup: GrpoSetup, run_dir: Path, on_batch_end: Callable[[int], None] | None = None) -> dict:
    """The full run: train_step for batches 1..cfg.total_batches, with logging, validation, checkpoints, resume.

    Contract
    - run_dir/metrics.jsonl: one line per batch {"batch", "kind": "train", ...} and one per validation
      {"batch", "kind": "val", ...}; each is also printed as one line (progress_line).
      run_dir/invalid.jsonl: one line per penalised training turn {"batch", ...penalised_turns row}.
      run_dir/ckpt: latest checkpoint; run_dir/best: best-on-val.
    - Resume: if run_dir/ckpt exists, restore adapter, optimiser, RNG states, and extra (best val win
      rate), drop metrics and invalid lines after the checkpointed batch, continue from the next batch. A killed
      and resumed run produces the same metrics file as an uninterrupted one (T4.9).
    - Games for batch b come from games_for_batch(seed, b). Validation every cfg.val_every batches on
      the first cfg.val_games val games (never test games). Checkpoint every cfg.checkpoint_every
      batches, after cfg.checkpoint_minutes of wall-clock time, after every validation, and at the end.
    - on_batch_end(batch) is called after each batch's metrics are written (tests use it to simulate a kill).
    - Returns {"last_batch", "best_val_win_rate", "best_batch"}.

    Tests: T4.9
    """
    # MENTOR-WRITTEN (understanding mode)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path, ckpt, best_dir = run_dir / "metrics.jsonl", run_dir / "ckpt", run_dir / "best"
    invalid_path = run_dir / "invalid.jsonl"
    params = [p for p in setup.model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    start, best = 1, {"best_val_win_rate": None, "best_batch": None}
    if (ckpt / "meta.json").exists():
        step, extra = load_checkpoint(ckpt, setup.model, optimiser)
        start, best = step + 1, {**best, **extra}
        _truncate_metrics(metrics_path, step)
        _truncate_metrics(invalid_path, step)
    else:  # fresh run: no stale lines
        metrics_path.unlink(missing_ok=True)
        invalid_path.unlink(missing_ok=True)

    val_games = setup.val_games[: cfg.val_games]
    last_ckpt_time = time.monotonic()
    for b in range(start, cfg.total_batches + 1):
        invalid: list[dict] = []
        games = games_for_batch(setup.train_games, cfg.games_per_step, cfg.seed, b)
        row = {"batch": b, "kind": "train", **train_step(setup, optimiser, games, cfg, invalid)}
        _append(invalid_path, *({"batch": b, **r} for r in invalid))
        _append(metrics_path, row)
        print(progress_line(row, cfg.total_batches), flush=True)
        do_ckpt = b % cfg.checkpoint_every == 0 or b == cfg.total_batches
        if val_games and b % cfg.val_every == 0:
            v = evaluate(setup, val_games, cfg.gen_batch)
            val_row = {"batch": b, "kind": "val", **v}
            _append(metrics_path, val_row)
            print(progress_line(val_row, cfg.total_batches), flush=True)
            if best["best_val_win_rate"] is None or v["win_rate"] > best["best_val_win_rate"]:
                best = {"best_val_win_rate": v["win_rate"], "best_batch": b}
                save_checkpoint(best_dir, setup.model, optimiser, b, best)
            do_ckpt = True
        if do_ckpt or time.monotonic() - last_ckpt_time > 60 * cfg.checkpoint_minutes:
            save_checkpoint(ckpt, setup.model, optimiser, b, best)
            last_ckpt_time = time.monotonic()
        if on_batch_end is not None:
            on_batch_end(b)
    return {"last_batch": cfg.total_batches, **best}


__all__ = [
    "TurnItem", "episodes_to_items", "pack_micro_batches", "score_items", "update", "games_for_batch",
    "GrpoSetup", "penalised_turns", "progress_line", "train_step", "evaluate", "train", "replace",
]
