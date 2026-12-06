"""Phase 3 -> 4 readiness check: on how many games would GRPO get a learning signal?

Plays G rollouts of the LLM policy (untrained adapter) on N train games, saves the trajectories
and reports the share of games whose G returns are not all equal (eval.signal.group_signal).

Usage (GPU machine)
    python scripts/measure_variance.py --games 50            # G from configs/model.yaml
    python scripts/measure_variance.py --games 50 --group-size 8 --run-id variance_l1

Outputs
    data/trajectories/<run_id>/episodes.jsonl
    runs/<run_id>/signal.json       group_signal summary + settings + timing

Train seeds only: this is a property of the training distribution.
Plumbing (mentor-written): all logic lives in fagent; this file only calls it.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from fagent.envs.games import game_paths
from fagent.eval.signal import group_signal
from fagent.rollout.recorder import read_episodes, write_episode
from fagent.rollout.runner import RolloutConfig, play_group
from fagent.utils.config import load_level, load_prompt, load_reward


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--games", type=int, default=50, help="number of train games (random sample, seeded)")
    p.add_argument("--group-size", type=int, default=None, help="G (default: configs/model.yaml group_size)")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--run-id", default="variance_baseline")
    p.add_argument("--games-root", type=Path, default=Path("data/games"))
    p.add_argument("--traj-root", type=Path, default=Path("data/trajectories"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer
    from fagent.utils.config import load_model_config

    run_dir, traj_dir = args.runs_root / args.run_id, args.traj_root / args.run_id
    if (run_dir.exists() or traj_dir.exists()) and not args.overwrite:
        print(f"run '{args.run_id}' exists; use --overwrite or --run-id", file=sys.stderr)
        return 2
    for d in (run_dir, traj_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    traj_file = traj_dir / "episodes.jsonl"

    level, mcfg = load_level(args.level), load_model_config()
    G = args.group_size or mcfg.group_size
    games = game_paths(level, "train", args.games_root)
    games = random.Random(args.sample_seed).sample(games, min(args.games, len(games)))

    model, tok = load_model_and_tokenizer(mcfg)
    model = attach_lora(model, mcfg)
    policy = LLMPolicy(model, tok, mcfg)
    rcfg = RolloutConfig(
        prompt=load_prompt(), max_turns=level.max_episode_steps, level=level.level, reward=load_reward(),
        count_tokens=lambda s: len(tok(s, add_special_tokens=False).input_ids),
    )

    t0 = time.perf_counter()
    for i, (seed, path) in enumerate(games, start=1):
        for ep in play_group(policy, path, G, rcfg, game_seed=seed, max_steps=level.max_episode_steps):
            write_episode(traj_file, ep)
        print(f"  {i}/{len(games)} games  ({time.perf_counter() - t0:.0f} s)")
    elapsed = time.perf_counter() - t0

    episodes = read_episodes(traj_file)
    summary = {
        "run_id": args.run_id, "level": level.level, "split": "train", "group_size": G,
        "game_seeds": sorted(s for s, _ in games), "sample_seed": args.sample_seed,
        **group_signal(episodes),
        "win_rate": sum(e.won for e in episodes) / len(episodes),
        "seconds": round(elapsed, 1), "total_turns": sum(e.num_turns for e in episodes),
        "prompt": asdict(rcfg.prompt), "reward": asdict(rcfg.reward), "model": asdict(mcfg),
    }
    (run_dir / "signal.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{args.run_id}: {summary['n_games']} games x G={G} | non-zero variance "
        f"{summary['frac_nonzero_variance']:.2f} | all won {summary['frac_all_won']:.2f} | "
        f"all lost {summary['frac_all_lost']:.2f} | penalty-only {summary['frac_signal_from_penalty_only']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
