"""Measure GPU memory and speed for batched rollouts and training micro-batches (Phase 4 budget).

Uses real turns from a recorded run (prompts and generated actions), so sequence lengths match the
game. Two sweeps:

  generate  B prompts at once (left-padded, sampling as in LLMPolicy): peak memory, seconds per turn.
  train     forward + backward + one AdamW step on a micro-batch of about M tokens, logits kept
            only for the action positions: peak memory, tokens per second.

Pick the largest setting whose peak stays under --target-gib (default 20.5 GiB on a 24 GiB 4090,
leaving room for fragmentation). Results go to runs/<run_id>/sweep.json.

Usage (GPU machine)
    python scripts/memory_sweep.py
    python scripts/memory_sweep.py --gen-batch 32 64 96 128 --max-new 96 --train-tokens 4096 8192 12288
    python scripts/memory_sweep.py --grad-ckpt          # training sweep with gradient checkpointing

Plumbing (mentor-written): measures only, no training logic. Position ids under left padding are
not corrected; that does not change memory or speed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

from fagent.rollout.recorder import read_episodes
from fagent.utils.config import load_model_config

GIB = 1024**3


def left_pad(seqs: list[list[int]], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    return ids.to(device), mask.to(device)


def reset():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("data/trajectories/variance_l1/episodes.jsonl"))
    p.add_argument("--gen-batch", type=int, nargs="*", default=[16, 32, 64, 96, 128, 160])
    p.add_argument("--max-new", type=int, default=96, help="max_new_tokens for the generate sweep")
    p.add_argument("--train-tokens", type=int, nargs="*", default=[2048, 4096, 8192, 12288, 16384])
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--target-gib", type=float, default=20.5)
    p.add_argument("--run-id", default="memory_sweep")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("needs a CUDA GPU", file=sys.stderr)
        return 2

    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer

    kernels = {}
    for name in ("fla", "causal_conv1d"):
        try:
            __import__(name)
            kernels[name] = True
        except ImportError:
            kernels[name] = False

    mcfg = load_model_config()
    model, tok = load_model_and_tokenizer(mcfg)
    model = attach_lora(model, mcfg)
    policy = LLMPolicy(model, tok, mcfg)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    base_gib = torch.cuda.memory_allocated() / GIB

    turns = [t for e in read_episodes(args.source) for t in e.turns if t.action_token_ids]
    rng = random.Random(args.seed)
    print(f"{len(turns)} turns from {args.source} | weights+adapter {base_gib:.2f} GiB | kernels {kernels}")

    # ---- generate sweep ----
    gen = []
    model.eval()
    for B in args.gen_batch:
        batch = rng.sample(turns, min(B, len(turns)))
        prompts = [policy.encode_prompt(t.prompt).tolist() for t in batch]
        ids, mask = left_pad(prompts, pad, dev)
        reset()
        row = {"batch": B, "max_prompt_tokens": ids.shape[1]}
        try:
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    ids, attention_mask=mask, do_sample=True, temperature=mcfg.temperature, top_p=mcfg.top_p,
                    top_k=0, max_new_tokens=args.max_new, pad_token_id=pad,
                )
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            row |= {"peak_gib": round(torch.cuda.max_memory_allocated() / GIB, 2), "seconds": round(sec, 2),
                    "s_per_turn": round(sec / B, 4), "decode_steps": out.shape[1] - ids.shape[1]}
        except torch.cuda.OutOfMemoryError:
            row |= {"oom": True}
        del ids, mask
        gen.append(row)
        print("generate", row)

    # ---- train sweep ----
    train = []
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-6)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()
    for M in args.train_tokens:
        pool = rng.sample(turns, len(turns))
        seqs, acts = [], []
        for t in pool:  # add turns while the padded micro-batch stays within M tokens
            s = policy.encode_prompt(t.prompt).tolist() + list(t.action_token_ids)
            if (len(seqs) + 1) * max([len(s)] + [len(x) for x in seqs]) > M:
                break
            seqs.append(s)
            acts.append(len(t.action_token_ids))
        if not seqs:
            continue
        ids, mask = left_pad(seqs, pad, dev)
        A = max(acts)
        reset()
        row = {"tokens_budget": M, "sequences": len(seqs), "padded_tokens": ids.numel(), "grad_ckpt": args.grad_ckpt}
        try:
            t0 = time.perf_counter()
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=A + 1).logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, ids[:, -A:].unsqueeze(-1)).squeeze(-1)
            amask = torch.zeros_like(lp)
            for i, a in enumerate(acts):
                amask[i, A - a:] = 1
            loss = -(lp * amask).sum() / amask.sum()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            row |= {"peak_gib": round(torch.cuda.max_memory_allocated() / GIB, 2), "seconds": round(sec, 2),
                    "tokens_per_s": round(ids.numel() / sec)}
            del logits, lp, loss
        except torch.cuda.OutOfMemoryError:
            row |= {"oom": True}
            opt.zero_grad(set_to_none=True)
        del ids, mask
        train.append(row)
        print("train", row)

    def best(rows, key):
        ok = [r for r in rows if not r.get("oom") and r["peak_gib"] <= args.target_gib]
        return max(ok, key=lambda r: r[key]) if ok else None

    summary = {
        "gpu": torch.cuda.get_device_name(), "device_gib": round(torch.cuda.get_device_properties(0).total_memory / GIB, 1),
        "weights_adapter_gib": round(base_gib, 2), "kernels": kernels, "target_gib": args.target_gib,
        "max_new_tokens": args.max_new, "generate": gen, "train": train,
        "best_generate": best(gen, "batch"), "best_train": best(train, "tokens_budget"),
    }
    out_dir = Path("runs") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ("sweep_ckpt.json" if args.grad_ckpt else "sweep.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print("best generate:", summary["best_generate"])
    print("best train:   ", summary["best_train"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
