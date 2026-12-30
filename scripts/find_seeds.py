"""Find the usable game seeds of a level where tw-make fails on many of them (level 2).

Usage
    python scripts/find_seeds.py --level 2 --workers 12

For each split it tries seeds upwards from the split's start until it has enough usable games, then
writes the seed ranges and exclude_seeds into configs/games/level_<N>.yaml. Usable means: tw-make builds
the game, its walkthrough wins, max_score equals quest_breadth, and no point depends on a door (see
scores_on_door). The games themselves are kept in
data/games/, so make_games.py has nothing left to build on this machine. Safe to stop and run again: results
are saved per seed in runs/seed_search/level_<N>.jsonl.

Plumbing (mentor-written): game logic lives in fagent.envs.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from fagent.envs.generate import build_game
from fagent.envs.textworld_env import TextWorldEnv
from fagent.utils.config import SPLITS, LevelConfig, config_dir, load_level

WANT = {"train": 200, "val": 50, "test": 100}
BLOCK = 100_000  # seeds reserved per split
MARK = "# --- seeds (generated) ---\n"


def scores_on_door(game: Path) -> bool:
    """True if any subquest is won by an action on a door, such as locking it.

    A door can be used from two rooms, but the point counts in only one of them, and the goal text need not
    say which: a player can do what the goal says and not win (docs/level_2_redesign.md).
    """
    quests = json.loads(game.with_suffix(".json").read_text(encoding="utf-8"))["quests"]
    return any(
        arg["type"] == "d"
        for quest in quests
        for event in quest["win_events"]
        for fact in event["condition"]["preconditions"]
        for arg in fact["arguments"]
    )


def try_seed(level: LevelConfig, seed: int, out_dir: Path) -> tuple[int, str]:
    """(seed, "ok" or why the seed is unusable). Files of unusable games are removed."""
    try:
        game = build_game(level, seed, out_dir)
    except RuntimeError as e:
        if "tw-make failed" not in str(e):
            raise
        why = "not built"
    else:
        env = TextWorldEnv(game, level.max_episode_steps)
        try:
            r = env.reset()
            max_score = r.info["max_score"]
            for cmd in r.info["policy_commands"]:
                if r.done:
                    break
                r = env.step(cmd)
            won = r.done and r.info["won"] and r.score == max_score
        finally:
            env.close()
        if not won:
            why = "walkthrough fails"
        elif max_score != (level.quest_breadth or max_score):
            why = f"max_score {max_score}"
        elif scores_on_door(game):
            why = "scores on a door"
        else:
            return seed, "ok"
    for f in out_dir.glob(f"seed_{seed}.*"):
        f.unlink()
    return seed, why


def search(level: LevelConfig, split: str, want: int, workers: int, out_dir: Path, log: Path) -> dict[int, str]:
    """Results for every seed from the split's start up to its `want`-th usable one."""
    start = level.splits[split].start
    done: dict[int, str] = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if start <= r["seed"] < start + BLOCK and (r["result"] != "ok" or (out_dir / f"seed_{r['seed']}.z8").is_file()):
                done[r["seed"]] = r["result"]
    with ProcessPoolExecutor(workers) as pool:
        while sum(v == "ok" for v in done.values()) < want:
            todo = list(islice((s for s in range(start, start + BLOCK) if s not in done), workers * 4))
            for seed, result in pool.map(try_seed, [level] * len(todo), todo, [out_dir] * len(todo)):
                done[seed] = result
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"seed": seed, "result": result}) + "\n")
            print(f"[{split}] tried {len(done)}, usable {sum(v == 'ok' for v in done.values())}/{want}", flush=True)
    last = sorted(s for s, v in done.items() if v == "ok")[want - 1]
    for s, v in done.items():
        if s > last and v == "ok":  # found beyond the block; not part of the split
            for f in out_dir.glob(f"seed_{s}.*"):
                f.unlink()
    return {s: v for s, v in sorted(done.items()) if s <= last}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("data/games"))
    args = p.parse_args()
    level = load_level(args.level)
    path = config_dir() / "games" / f"level_{args.level}.yaml"
    head, mark, _ = path.read_text(encoding="utf-8").partition(MARK)
    if not mark:
        p.error(f"{path} has no line {MARK.strip()!r}; its seeds are not managed by this script")
    log = Path("runs/seed_search") / f"level_{args.level}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)

    lines, excluded = ["splits:"], []
    for split in SPLITS:
        out_dir = args.out / f"level_{args.level}" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        results = search(level, split, WANT[split], args.workers, out_dir, log)
        lines.append(f"  {split}: {{start: {min(results)}, count: {len(results)}}}")
        excluded += [s for s, v in results.items() if v != "ok"]
    ids = textwrap.fill(", ".join(map(str, excluded)), 108, initial_indent="  ", subsequent_indent="  ")
    path.write_text(head + mark + "\n".join(lines) + f"\n\nexclude_seeds: [\n{ids}\n]\n", encoding="utf-8")
    print(f"wrote {path}: {len(excluded)} excluded seeds")


if __name__ == "__main__":
    main()
