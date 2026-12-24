"""Evaluate a policy on a fixed set of games and save trajectories + metrics.

Usage
    python scripts/run_eval.py --policy random                    # A1.1: level 1, test split
    python scripts/run_eval.py --policy walkthrough --split val   # sanity check: should win ~100%
    python scripts/run_eval.py --policy llm --run-id llm_baseline # A2.1 + A2.2: untrained model (GPU)
    python scripts/run_eval.py --policy llm --adapter runs/grpo_A/best --run-id grpo_A_test  # A4.3: trained adapter

Outputs (run_id defaults to "<policy>_baseline")
    data/trajectories/<run_id>/episodes.jsonl    every turn + episode summary (frozen schema)
    runs/<run_id>/metrics.json                   metrics with 95% bootstrap intervals and sources
    runs/<run_id>/config.json                    everything needed to reproduce the run

Test seeds are used only through this script (BUILD_PLAN §2 conventions).
Plumbing (mentor-written): all logic lives in fagent; this file only calls it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from fagent.agent.policies import RandomPolicy, WalkthroughPolicy
from fagent.envs.games import game_paths
from fagent.eval.metrics import bootstrap_ci, summarise
from fagent.rollout.recorder import read_episodes, write_episode
from fagent.rollout.runner import RolloutConfig, play_group
from fagent.utils.config import SPLITS, load_eval, load_level, load_prompt, load_reward


def make_policy(name: str, seed: int, adapter: Path | None = None):
    """Return (policy, count_tokens or None, extra config for config.json)."""
    if name == "random":
        return RandomPolicy(seed=seed), None, {}
    if name == "walkthrough":
        return WalkthroughPolicy(), None, {}
    if name == "llm":
        # LoRA on the base model: untrained (identity at init), or trained weights from a checkpoint.
        from fagent.agent.llm_policy import LLMPolicy
        from fagent.model.load import attach_lora, load_model_and_tokenizer, trainable_report
        from fagent.utils.config import load_model_config

        mcfg = load_model_config()
        model, tok = load_model_and_tokenizer(mcfg)
        model = attach_lora(model, mcfg)
        info = {"model": asdict(mcfg), "trainable": trainable_report(model), "adapter": None}
        if adapter is not None:
            from fagent.train.checkpoint import load_adapter

            step, extra = load_adapter(adapter, model)
            info["adapter"] = {"path": str(adapter), "step": step, **extra}
            print(f"loaded adapter {adapter} (step {step})")
        count_tokens = lambda s: len(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
        return LLMPolicy(model, tok, mcfg), count_tokens, info
    raise ValueError(f"unknown policy {name!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["random", "walkthrough", "llm"], required=True)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--rollouts", type=int, default=1, help="episodes per game (G)")
    p.add_argument("--adapter", type=Path, default=None, metavar="CKPT_DIR",
                   help="llm only: checkpoint directory with trained adapter weights (default: untrained)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--games-root", type=Path, default=Path("data/games"))
    p.add_argument("--traj-root", type=Path, default=Path("data/trajectories"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--overwrite", action="store_true", help="replace an existing run with the same id")
    args = p.parse_args(argv)
    if args.adapter is not None:
        if args.policy != "llm":
            p.error("--adapter needs --policy llm")
        if args.run_id is None:
            p.error("--adapter needs --run-id (the default name is the untrained baseline's)")
        if not (args.adapter / "meta.json").is_file():
            p.error(f"--adapter: no checkpoint in {args.adapter}")

    run_id = args.run_id or f"{args.policy}_baseline"
    run_dir, traj_dir = args.runs_root / run_id, args.traj_root / run_id
    traj_file = traj_dir / "episodes.jsonl"
    if (run_dir.exists() or traj_dir.exists()) and not args.overwrite:
        print(f"run '{run_id}' already exists ({run_dir}, {traj_dir}); use --overwrite or --run-id", file=sys.stderr)
        return 2
    for d in (run_dir, traj_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    level, prompt_cfg, eval_cfg, reward_cfg = load_level(args.level), load_prompt(), load_eval(), load_reward()
    games = game_paths(level, args.split, args.games_root)
    policy, count_tokens, policy_info = make_policy(args.policy, eval_cfg.random_policy_seed, args.adapter)
    rcfg = RolloutConfig(prompt=prompt_cfg, max_turns=level.max_episode_steps, level=level.level, reward=reward_cfg,
                         **({"count_tokens": count_tokens} if count_tokens else {}))

    config = {
        "run_id": run_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": args.policy,
        "level": asdict(level) | {"exclude_seeds": sorted(level.exclude_seeds)},
        "split": args.split,
        "rollouts_per_game": args.rollouts,
        "n_games": len(games),
        "prompt": asdict(prompt_cfg),
        "reward": asdict(reward_cfg),
        "eval": asdict(eval_cfg),
        "max_turns": rcfg.max_turns,
        "history_measure": "tokens" if count_tokens else "words",
        **policy_info,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    t0 = time.perf_counter()
    for i, (seed, path) in enumerate(games, start=1):
        for ep in play_group(policy, path, args.rollouts, rcfg, game_seed=seed, max_steps=level.max_episode_steps):
            write_episode(traj_file, ep)
        if i % 10 == 0 or i == len(games):
            print(f"  {i}/{len(games)} games  ({time.perf_counter() - t0:.0f} s)")
    elapsed = time.perf_counter() - t0

    # Metrics are computed from the saved file, so they always match what was recorded.
    episodes = read_episodes(traj_file)
    m = summarise(episodes)
    ci = lambda vals: bootstrap_ci(vals, eval_cfg.bootstrap_samples, eval_cfg.alpha, eval_cfg.bootstrap_seed)  # noqa: E731
    metrics = {
        "run_id": run_id,
        "source": str(traj_file),
        "policy": args.policy,
        "level": level.level,
        "split": args.split,
        **m,
        "win_rate_ci": ci([float(e.won) for e in episodes]),
        "mean_norm_score_ci": ci([e.final_score / e.max_score for e in episodes]),
        "ci_level": 1 - eval_cfg.alpha,
        "total_turns": sum(e.num_turns for e in episodes),
        "seconds": round(elapsed, 1),
        "seconds_per_turn": round(elapsed / max(1, sum(e.num_turns for e in episodes)), 4),
        "turns_per_hour": round(3600 * sum(e.num_turns for e in episodes) / max(elapsed, 1e-9)),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    lo, hi = metrics["win_rate_ci"]
    turns_on_wins = m["mean_turns_on_wins"]
    print(
        f"{run_id}: {m['n_episodes']} episodes | win rate {m['win_rate']:.3f} [{lo:.3f}, {hi:.3f}] | "
        f"norm score {m['mean_norm_score']:.3f} | turns on wins "
        f"{'—' if turns_on_wins is None else f'{turns_on_wins:.1f}'} | invalid {m['invalid_rate']:.3f}"
    )
    print(f"metrics -> {run_dir / 'metrics.json'}\ntrajectories -> {traj_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
