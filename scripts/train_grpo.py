"""Train the LoRA adapter with GRPO (Phase 4, option A) on level-1 train games.

Usage
    # A4.1 smoke run: one train game, G 16, one update per batch, no validation
    python scripts/train_grpo.py --run-id smoke_A41 --game-seed 1000007 \
        --set games_per_step=1 --set group_size=16 --set minibatches=1 --set total_batches=20 --set val_every=1000

    # A4.2 full run (configs/train_grpo.yaml as is)
    python scripts/train_grpo.py --run-id grpo_A

Re-running the same command resumes from runs/<run_id>/ckpt if it exists.

Outputs (runs/<run_id>/)
    config.json      every setting, trainable-parameter report, git commit
    metrics.jsonl    one line per batch ("kind": "train") and per validation ("kind": "val")
    invalid.jsonl    one line per penalised training turn: reason (no_command / offlist), command, full reply
    ckpt/, best/     latest and best-on-val checkpoints (adapter + optimiser + RNG states)

Plumbing (mentor-written): all logic lives in fagent; this file only builds the setup and calls train().
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

from fagent.envs.games import game_paths
from fagent.rollout.runner import RolloutConfig
from fagent.utils.config import load_level, load_model_config, load_prompt, load_reward, load_train, train_from_dict


def apply_overrides(cfg, pairs: list[str]):
    """--set key=value (value parsed as YAML), re-validated through train_from_dict."""
    d = asdict(cfg)
    names = {f.name for f in fields(cfg)}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in names:
            raise SystemExit(f"--set: unknown train setting {key!r}; known: {sorted(names)}")
        d[key] = yaml.safe_load(value)
    return train_from_dict(d, where="train_grpo.yaml + --set")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a train_grpo.yaml value")
    p.add_argument("--game-seed", type=int, action="append", default=None, help="train only on these train seeds")
    p.add_argument("--games-root", type=Path, default=Path("data/games"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = p.parse_args(argv)

    import torch

    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer, trainable_report
    from fagent.train.grpo import GrpoSetup, train

    level, prompt_cfg, reward_cfg, mcfg = load_level(args.level), load_prompt(), load_reward(), load_model_config()
    tcfg = apply_overrides(load_train(), args.set)
    train_games = game_paths(level, "train", args.games_root)
    if args.game_seed:
        wanted = set(args.game_seed)
        train_games = [g for g in train_games if g[0] in wanted]
        if len(train_games) != len(wanted):
            raise SystemExit(f"--game-seed: not all of {sorted(wanted)} are train seeds")
    val_games = game_paths(level, "val", args.games_root)

    torch.manual_seed(mcfg.seed)  # LoRA's A matrices come from the global RNG: a fresh run is repeatable
    model, tok = load_model_and_tokenizer(mcfg)
    model = attach_lora(model, mcfg)
    policy = LLMPolicy(model, tok, mcfg)  # mcfg.max_new_tokens (256) is used for validation only
    count_tokens = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    train_roll = RolloutConfig(prompt=prompt_cfg, max_turns=tcfg.max_turns, level=level.level,
                               count_tokens=count_tokens, reward=reward_cfg)
    val_roll = replace(train_roll, max_turns=level.max_episode_steps)
    setup = GrpoSetup(
        model=model, tokenizer=tok, policy=policy, train_games=train_games, val_games=val_games,
        train_rollout=train_roll, val_rollout=val_roll,
        env_max_steps=max(level.max_episode_steps, tcfg.max_turns), val_max_new_tokens=mcfg.max_new_tokens,
    )

    run_dir = args.runs_root / args.run_id
    resuming = (run_dir / "ckpt" / "meta.json").exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    info = {
        "run_id": args.run_id,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "resumed": resuming,
        "git_commit": commit,
        "train": asdict(tcfg),
        "model": asdict(mcfg),
        "prompt": asdict(prompt_cfg),
        "reward": asdict(reward_cfg),
        "level": asdict(level) | {"exclude_seeds": sorted(level.exclude_seeds)},
        "n_train_games": len(train_games),
        "train_game_seeds": [s for s, _ in train_games] if args.game_seed else "all",
        "n_val_games": min(tcfg.val_games, len(val_games)),
        "trainable": trainable_report(model),
    }
    name = "config.json" if not resuming else f"config.resume_{info['started'].replace(':', '')}.json"
    (run_dir / name).write_text(json.dumps(info, indent=2) + "\n")
    print(f"{'resuming' if resuming else 'starting'} {args.run_id}: {len(train_games)} train games, "
          f"{tcfg.total_batches} batches of {tcfg.games_per_step} x {tcfg.group_size}", flush=True)

    out = train(tcfg, setup, run_dir)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
