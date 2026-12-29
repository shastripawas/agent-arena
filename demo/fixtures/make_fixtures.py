"""Write the made-up sample data used by --mock and the tests.

    python -m demo.fixtures.make_fixtures

Everything here is invented. Prompts, records and metrics go through fagent's own code, so the files
have exactly the shape of real runs. Metrics and config files carry "sample": true; the recorded games
cannot (their schema is frozen and rejects extra fields), so they sit in sample_trajectories/ instead.
The folders are not called runs/ and trajectories/ because .gitignore skips runs/ and data/ at any depth.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fagent.agent.history import History
from fagent.agent.prompt import build_prompt
from fagent.eval.metrics import bootstrap_ci, summarise
from fagent.reward.reward import compute_reward
from fagent.rollout.recorder import write_episode
from fagent.rollout.schema import EpisodeRecord, TurnRecord
from fagent.utils.config import RewardConfig, load_prompt, load_reward

HERE = Path(__file__).resolve().parent
MAX_TURNS = 8
GOAL = "This is a sample game. Find the key, unlock the chest in the bedroom, and take the coin."
KITCHEN = "-= Kitchen =-\nYou are in the kitchen. There is a table. On the table is a key. A door leads east."
BEDROOM = "-= Bedroom =-\nYou are in the bedroom. There is a chest here. A door leads west."
IN_K, IN_B = ["go east", "inventory", "look", "take key"], ["examine chest", "go west", "inventory", "look"]

# One scripted turn: (reasoning, command or None, reply, score after it, valid commands before it)
TAKE = ("The goal needs a key and I can see one on the table.", "take key", "You pick up the key.", 1, IN_K)
EAST = ("The chest is in the bedroom, and the only door leads east.", "go east", BEDROOM, 1, ["go east", "inventory", "look"])
UNLOCK = ("The chest is locked and I hold the key.", "unlock chest with key", "You unlock the chest.", 2, IN_B + ["unlock chest with key"])
OPEN = ("Unlocked, but still closed.", "open chest", "You open the chest. Inside is a coin.", 2, IN_B + ["open chest"])
COIN = ("The coin is the goal.", "take coin", "You take the coin. You win!", 3, IN_B + ["take coin"])
LOOK = ("Let me look around first.", "look", KITCHEN, 0, IN_K)
LOST_WORDS = ("I should probably look for a key somewhere, or maybe the chest is already open, or", None, None, 0, IN_K)
TRAP = ("There is a hatch, so I will try it.", "open hatch", "You fall through the hatch. You lose!", 0, IN_K + ["open hatch"])

SCRIPTS = {
    "quick": ([TAKE, EAST, UNLOCK, OPEN, COIN], "won"),
    "slow": ([LOOK, LOST_WORDS, TAKE, EAST, UNLOCK, OPEN, COIN], "won"),
    "limit": ([LOOK, LOST_WORDS, LOOK, LOOK, LOST_WORDS, LOOK, LOOK, LOOK], "limit"),
    "lost": ([LOOK, TRAP], "lost"),
}
# Outcomes of the four sample games per agent and level.
PLAN = {
    "random": {1: ["slow", "limit", "limit", "lost"], 2: ["limit"] * 3 + ["lost"], 3: ["limit"] * 4},
    "untrained": {1: ["slow", "slow", "limit", "lost"], 2: ["slow", "limit", "limit", "lost"], 3: ["limit"] * 3 + ["lost"]},
    "trained": {1: ["quick"] * 4, 2: ["quick", "quick", "slow", "limit"], 3: ["quick", "slow", "limit", "limit"]},
}


def episode(level: int, i: int, agent: str, script: str, reward: RewardConfig) -> EpisodeRecord:
    prompt_cfg, history = load_prompt(), History()
    steps, outcome = SCRIPTS[script]
    seed, turns, prev, newest = level * 1_000_000 + 200_000 + i, [], 0, f"{GOAL}\n\n{KITCHEN}"
    eid = f"L{level}_s{seed}_r0"
    for k, (why, cmd, reply, score, valid) in enumerate(steps):
        reply = prompt_cfg.invalid_feedback if cmd is None else reply
        text, cut = history.render(prompt_cfg.history_budget)
        turns.append(TurnRecord(
            episode_id=eid, game_seed=seed, level=level, rollout=0, turn=k,
            prompt=build_prompt(GOAL, text, newest, valid, prompt_cfg),
            model_output=why if cmd is None else f"{why}\n\nCOMMAND: {cmd}\n", command=cmd, valid=cmd is not None,
            observation=reply, score=score, max_score=3, reward=compute_reward(prev, score, 3, cmd is None, reward),
            done=k == len(steps) - 1, history_truncated=cut,
        ))
        history.add(cmd or prompt_cfg.invalid_command_label, reply)
        prev, newest = score, reply
    return EpisodeRecord(
        episode_id=eid, game_seed=seed, level=level, rollout=0, policy=agent, num_turns=len(turns),
        invalid_turns=sum(not t.valid for t in turns), final_score=prev, max_score=3, won=outcome == "won",
        lost=outcome == "lost", total_reward=sum(t.reward for t in turns), turns=turns,
    )


def dump(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    runs, traj, reward = HERE / "sample_runs", HERE / "sample_trajectories", load_reward()
    for folder in (runs, traj):
        shutil.rmtree(folder, ignore_errors=True)

    def level_config(level: int) -> dict:
        return {"level": level, "splits": {"test": {"start": level * 1_000_000 + 200_000, "count": 100}}}

    levels = [{"level": n, "name": f"Level {n}", "runs": {}} for n in (1, 2, 3)]
    for agent, plan in PLAN.items():
        for level, scripts in plan.items():
            run_id = f"sample_{agent}_l{level}"
            levels[level - 1]["runs"][agent] = run_id
            eps = [episode(level, i, agent, s, reward) for i, s in enumerate(scripts)]
            for e in eps:
                write_episode(traj / run_id / "episodes.jsonl", e)
            dump(runs / run_id / "metrics.json", {
                "sample": True, "run_id": run_id, "level": level, "split": "test", **summarise(eps), "ci_level": 0.95,
                "win_rate_ci": bootstrap_ci([float(e.won) for e in eps], 1000, 0.05, 0),
                "mean_norm_score_ci": bootstrap_ci([e.final_score / e.max_score for e in eps], 1000, 0.05, 0),
            })
            dump(runs / run_id / "config.json", {
                "sample": True, "run_id": run_id, "split": "test", "max_turns": MAX_TURNS, "level": level_config(level),
                "prompt": {"admissible_header": load_prompt().admissible_header},
            })

    dump(runs / "sample_training" / "config.json", {
        "sample": True, "run_id": "sample_training", "level": level_config(1),
        "model": {"model_id": "sample-model", "lora_r": 16}, "train": {"total_batches": 20, "lr": 1e-5},
    })
    with open(runs / "sample_training" / "metrics.jsonl", "w", encoding="utf-8") as f:
        for b in range(1, 21):
            level = round(0.3 + 0.03 * b - (0.04 if b % 4 == 0 else 0), 3)
            f.write(json.dumps({"sample": True, "batch": b, "kind": "train", "mean_return": level, "win_rate": level}) + "\n")
            if b % 5 == 0:
                f.write(json.dumps({"sample": True, "batch": b, "kind": "val", "win_rate": level}) + "\n")

    dump(HERE / "sources.json", {
        "sample": True,
        "agents": [
            {"id": "random", "name": "Random", "detail": "Sample agent"},
            {"id": "untrained", "name": "Untrained", "detail": "Sample agent"},
            {"id": "trained", "name": "Trained", "detail": "Sample agent"},
        ],
        "levels": levels,
        "headline": {"level": 1, "before": "untrained", "after": "trained"},
        "training": ["sample_training"],
        "notes": {},
    })


if __name__ == "__main__":
    main()
