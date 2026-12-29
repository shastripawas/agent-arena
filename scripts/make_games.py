"""Generate the games for one level's splits, check the walkthroughs, and record timings.

Usage
    python scripts/make_games.py                       # level 1, all splits, into data/games/
    python scripts/make_games.py --level 1 --splits val test
    python scripts/make_games.py --no-check            # skip the walkthrough check

Outputs
    data/games/level_<N>/<split>/seed_<seed>.z8        (plus .json and .ni)
    runs/phase0_games/level_<N>.json                    summary for the Phase 0 handoff:
        seed ranges, games built vs skipped, seconds per built game, walkthrough-failed seeds

Plumbing (mentor-written): all game logic lives in fagent.envs; this file only calls it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from fagent.envs.generate import build_split
from fagent.envs.splits import seeds_for
from fagent.envs.textworld_env import TextWorldEnv
from fagent.utils.config import SPLITS, load_level

def walkthrough_wins(game: Path, max_steps: int) -> bool:
    """Play the game's own walkthrough; True if it ends won with full score (T0.6 criterion)."""
    env = TextWorldEnv(game, max_steps)
    try:
        r = env.reset()
        for cmd in r.info["policy_commands"]:
            if r.done:
                break
            r = env.step(cmd)
        return r.done and r.info["won"] and r.score == r.info["max_score"]
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--out", type=Path, default=Path("data/games"), help="root folder for games")
    p.add_argument("--summary-dir", type=Path, default=Path("runs/phase0_games"))
    p.add_argument("--no-check", action="store_true", help="skip the walkthrough check")
    args = p.parse_args(argv)

    level = load_level(args.level)
    summary = {
        "level": args.level,
        "config": {
            "world_size": level.world_size,
            "nb_objects": level.nb_objects,
            "quest_length": level.quest_length,
            "quest_breadth": level.quest_breadth,
            "max_episode_steps": level.max_episode_steps,
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "splits": {},
    }
    any_failed = False

    for split in args.splits:
        seeds = [s for s in seeds_for(level, split) if s not in level.exclude_seeds]
        out_dir = args.out / f"level_{args.level}" / split
        already = sum((out_dir / f"seed_{s}.z8").is_file() for s in seeds)
        print(f"[{split}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} games, {already} already present) -> {out_dir}")

        t0 = time.perf_counter()
        paths = build_split(level, split, out_dir)
        elapsed = time.perf_counter() - t0
        built = len(paths) - already
        per_game = elapsed / built if built else None
        timing = f"{per_game:.2f} s/game" if per_game is not None else "nothing to build"
        print(f"[{split}] built {built} in {elapsed:.1f} s ({timing})")

        walkthrough_failed: list[int] = []
        if not args.no_check:
            for seed, game in zip(seeds, paths):
                if not walkthrough_wins(game, level.max_episode_steps):
                    walkthrough_failed.append(seed)
            status = f"walkthrough-failed seeds: {walkthrough_failed}" if walkthrough_failed else "all walkthroughs win"
            print(f"[{split}] walkthrough check: {status}")
            any_failed |= bool(walkthrough_failed)

        summary["splits"][split] = {
            "seed_start": seeds[0],
            "seed_stop_inclusive": seeds[-1],
            "count": len(seeds),
            "dir": str(out_dir),
            "built": built,
            "skipped_existing": already,
            "build_seconds": round(elapsed, 2),
            "seconds_per_built_game": round(per_game, 3) if per_game is not None else None,
            "walkthrough_checked": not args.no_check,
            "walkthrough_failed_seeds": walkthrough_failed,
        }

    args.summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary_dir / f"level_{args.level}.json"
    # Merge with an earlier summary: running one split at a time keeps the others, and a
    # rerun that builds or checks nothing keeps the earlier timing / check results.
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text()).get("splits", {})
        for split, now in summary["splits"].items():
            before = previous.get(split)
            if before is None:
                continue
            if now["built"] == 0 and before.get("seconds_per_built_game") is not None:
                for key in ("built", "skipped_existing", "build_seconds", "seconds_per_built_game"):
                    now[key] = before[key]
            if not now["walkthrough_checked"] and before.get("walkthrough_checked"):
                now["walkthrough_checked"] = True
                now["walkthrough_failed_seeds"] = before["walkthrough_failed_seeds"]
        summary["splits"] = {**previous, **summary["splits"]}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary -> {summary_path}")

    if any_failed:
        print("Some walkthroughs fail: record these seeds in the handoff and add them to exclude_seeds.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
