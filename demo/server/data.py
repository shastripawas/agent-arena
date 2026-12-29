"""Read results, training curves and recorded games, and shape them for the API and the static export.

`sources.json` names the runs; every number comes from the run files themselves. Needs neither torch
nor textworld. Loading fails loudly if a run's files disagree or contain anything but test games.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fagent.agent.observation import clean_observation
from fagent.agent.parser import MARKER
from fagent.rollout.recorder import read_episodes
from fagent.rollout.schema import EpisodeRecord, TurnRecord

from demo.server import schemas as S

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "demo"

# Headings written by fagent.agent.prompt.build_prompt (test_prompt_headings fails if they change).
GOAL, HISTORY, NOW = "Goal:\n", "\n\nWhat has happened so far:\n", "\n\nNow:\n"
OLD_VALID_HEADER = "Valid commands:"  # runs made before the heading moved into the prompt config

# Settings shown next to the training curve: (section, key) in the run's config.json.
CONFIG_KEYS = [
    ("model", "model_id"), ("model", "lora_r"), ("train", "total_batches"), ("train", "games_per_step"),
    ("train", "group_size"), ("train", "minibatches"), ("train", "max_turns"), ("train", "lr"), ("train", "clip_eps"),
]
TILES = [
    ("win_rate", "Win rate", "percent", True), ("score", "Average score", "number", True),
    ("turns_to_win", "Turns to win", "number", False), ("invalid_rate", "Replies without a command", "percent", False),
]


class DataError(ValueError):
    """The run files are missing, disagree with each other, or hold games that must not be shown."""


class NotFound(KeyError):
    """No such run or episode."""


def split_reply(text: str) -> str:
    """The reply without its last command line (the line parse_command reads)."""
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().upper().startswith(MARKER):
            del lines[i]
            break
    return "\n".join(lines).strip()


def read_prompt(turn: TurnRecord, valid_header: str) -> tuple[str, str, list[str] | None]:
    """(goal, newest observation, valid commands) from the exact prompt the agent saw."""
    user = turn.prompt[-1]["content"]
    head, now, tail = user.rpartition(NOW)
    if not now or not head.startswith(GOAL):
        raise DataError(f"{turn.episode_id} turn {turn.turn}: prompt headings not recognised")
    goal = head[len(GOAL):].split(HISTORY, 1)[0]
    observation, found, commands = tail.rpartition(f"\n\n{valid_header}\n")
    if not found:
        observation = tail
    return goal.strip(), clean_observation(observation), commands.split("\n") if found else None


def outcome_of(e: EpisodeRecord) -> str:
    return "won" if e.won else "lost" if e.lost else "limit"


class Store:
    """All data behind the GET endpoints. Loaded once, read-only afterwards."""

    def __init__(self, sources: Path, runs: Path, trajectories: Path, root: Path = REPO):
        self.runs_dir, self.traj_dir, self.root = Path(runs), Path(trajectories), Path(root)
        self.src = _load_json(Path(sources))
        self.sample: bool = self.src["sample"]
        self.agents = [S.Agent(**a) for a in self.src["agents"]]
        self.levels = [S.Level(level=x["level"], name=x["name"]) for x in self.src["levels"]]
        self.rows: list[S.ResultRow] = []
        self.episodes: "OrderedDict[str, S.Episode]" = OrderedDict()
        self.max_turns = 0
        names = {a.id: a.name for a in self.agents}
        for lv in self.src["levels"]:
            for agent, run_id in lv["runs"].items():
                if agent not in names:
                    raise DataError(f"level {lv['level']}: unknown agent {agent!r}")
                self._load_run(lv["level"], agent, names[agent], run_id)
        self.training_runs = {r: self._load_training(r) for r in self.src["training"]}

    @classmethod
    def real(cls) -> "Store":
        return cls(DEMO / "sources.json", REPO / "runs", REPO / "data" / "trajectories")

    @classmethod
    def fixtures(cls) -> "Store":
        f = DEMO / "fixtures"
        return cls(f / "sources.json", f / "sample_runs", f / "sample_trajectories")

    # --- loading ---------------------------------------------------------------------------------

    def _source(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.name  # never expose a path outside the repository

    def _run_file(self, run_id: str, name: str) -> dict[str, Any]:
        doc = _load_json(self.runs_dir / run_id / name)
        if self.sample and doc.get("sample") is not True:
            raise DataError(f"{run_id}/{name}: a fixture must carry \"sample\": true")
        if not self.sample and doc.get("sample"):
            raise DataError(f"{run_id}/{name}: sample data listed as a real run")
        return doc

    def _load_run(self, level: int, agent: str, agent_name: str, run_id: str) -> None:
        m, cfg = self._run_file(run_id, "metrics.json"), self._run_file(run_id, "config.json")
        path = self.traj_dir / run_id / "episodes.jsonl"
        if not path.is_file():
            raise DataError(f"{run_id}: missing {self._source(path)}")
        eps = read_episodes(path)

        # The files must describe the same evaluation, on test games only.
        test = cfg["level"]["splits"]["test"]
        seeds = range(test["start"], test["start"] + test["count"])
        checks = {
            "metrics are not from the test split": m["split"] == "test" == cfg["split"],
            f"metrics are not level {level}": m["level"] == level == cfg["level"]["level"],
            "metrics and recorded games differ in number": m["n_episodes"] == len(eps) > 0,
            "win rate differs from the recorded games": abs(m["win_rate"] - sum(e.won for e in eps) / max(1, len(eps))) < 1e-9,
            "recorded games include non-test seeds": all(e.game_seed in seeds and e.level == level for e in eps),
        }
        for problem, ok in checks.items():
            if not ok:
                raise DataError(f"{run_id}: {problem}")

        self.max_turns = max(self.max_turns, cfg["max_turns"])
        self.rows.append(S.ResultRow(
            level=level, agent=agent, agent_name=agent_name, run_id=run_id, split=m["split"], n=m["n_episodes"],
            win_rate=S.Metric(value=m["win_rate"], ci=m["win_rate_ci"]),
            score=S.Metric(value=m["mean_norm_score"], ci=m["mean_norm_score_ci"]),
            turns_to_win=S.Metric(value=m["mean_turns_on_wins"], ci=None),
            invalid_rate=S.Metric(value=m["invalid_rate"], ci=None),
            ci_level=m["ci_level"], source=self._source(self.runs_dir / run_id / "metrics.json"),
            note=self.src.get("notes", {}).get(run_id),
        ))
        header = cfg["prompt"].get("admissible_header", OLD_VALID_HEADER)
        for e in eps:
            ep = self._episode(e, agent, agent_name, run_id, header, self._source(path))
            if ep.id in self.episodes:
                raise DataError(f"{run_id}: duplicate episode {e.episode_id}")
            self.episodes[ep.id] = ep

    def _episode(self, e: EpisodeRecord, agent: str, name: str, run_id: str, header: str, source: str) -> S.Episode:
        outcome = outcome_of(e)
        seen = [read_prompt(t, header) for t in e.turns]
        if not seen:
            raise DataError(f"{run_id}: episode {e.episode_id} has no turns")
        turns = [
            S.Turn(
                index=t.turn, reasoning=split_reply(t.model_output), command=t.command, valid=t.valid,
                valid_commands=commands, observation=clean_observation(t.observation), score=t.score,
                max_score=t.max_score, reward=t.reward, outcome=outcome if i == len(e.turns) - 1 else None,
            )
            for i, (t, (_, _, commands)) in enumerate(zip(e.turns, seen))
        ]
        return S.Episode(
            id=f"{run_id}__{e.episode_id}", run_id=run_id, agent=agent, agent_name=name, level=e.level,
            game_seed=e.game_seed, rollout=e.rollout, outcome=outcome, score=e.final_score, max_score=e.max_score,
            num_turns=e.num_turns, invalid_turns=e.invalid_turns, total_reward=e.total_reward, sample=self.sample,
            objective=seen[0][0], opening_observation=seen[0][1], turns=turns, source=source,
        )

    def _load_training(self, run_id: str) -> S.Training:
        cfg = self._run_file(run_id, "config.json")
        path = self.runs_dir / run_id / "metrics.jsonl"
        if not path.is_file():
            raise DataError(f"{run_id}: missing {self._source(path)}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return S.Training(
            sample=self.sample, run_id=run_id, level=cfg["level"]["level"], source=self._source(path),
            points=[S.TrainPoint(step=r["batch"], mean_return=r["mean_return"], win_rate=r["win_rate"])
                    for r in rows if r["kind"] == "train"],
            validation=[S.ValPoint(step=r["batch"], win_rate=r["win_rate"]) for r in rows if r["kind"] == "val"],
            config={k: cfg[s][k] for s, k in CONFIG_KEYS if k in cfg.get(s, {})},
        )

    # --- what the endpoints return -----------------------------------------------------------------

    def health(self, mode: str, live_reason: str | None) -> S.Health:
        return S.Health(
            mode=mode, sample=self.sample, live_reason=live_reason, agents=self.agents, levels=self.levels,
            training_runs=list(self.training_runs), max_turns=self.max_turns,
        )

    def results(self) -> S.Results:
        return S.Results(sample=self.sample, rows=self.rows)

    def summary(self) -> S.Summary:
        h = self.src["headline"]
        rows = {r.agent: r for r in self.rows if r.level == h["level"]}
        for who in (h["before"], h["after"]):
            if who not in rows:
                raise NotFound(f"no level {h['level']} result for {who!r}")
        before, after = rows[h["before"]], rows[h["after"]]
        return S.Summary(sample=self.sample, level=h["level"], before=before, after=after, tiles=[
            S.Tile(key=k, label=label, unit=unit, higher_is_better=up, before=getattr(before, k), after=getattr(after, k))
            for k, label, unit, up in TILES
        ])

    def training(self, run_id: str) -> S.Training:
        if run_id not in self.training_runs:
            raise NotFound(f"no training run {run_id!r}")
        return self.training_runs[run_id]

    def episode_page(self, agent: str | None = None, level: int | None = None, outcome: str | None = None,
                     limit: int | None = 50, offset: int = 0) -> S.EpisodePage:
        """Matching games in listing order. limit None returns them all (used by the export)."""
        hits = [e for e in self.episodes.values()
                if agent in (None, e.agent) and level in (None, e.level) and outcome in (None, e.outcome)]
        page = hits[offset:] if limit is None else hits[offset:offset + limit]
        return S.EpisodePage(
            sample=self.sample, total=len(hits), limit=len(page) if limit is None else limit, offset=offset,
            items=[S.EpisodeSummary(**{k: getattr(e, k) for k in S.EpisodeSummary.model_fields}) for e in page],
        )

    def episode(self, episode_id: str) -> S.Episode:
        if episode_id not in self.episodes:
            raise NotFound(f"no recorded game {episode_id!r}")
        return self.episodes[episode_id]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DataError(f"missing file: {path.parent.name}/{path.name}")
    return json.loads(path.read_text(encoding="utf-8"))
