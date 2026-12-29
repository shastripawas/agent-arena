"""Every request and response shape of the API. The static export writes the same shapes to files."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["won", "lost", "limit"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Agent(Model):
    id: str
    name: str
    detail: str


class Level(Model):
    level: int
    name: str


class Health(Model):
    mode: Literal["live", "replay", "mock"]
    sample: bool  # true: every number and game is made up; the UI must show its banner
    live_reason: str | None  # why Play and Compare are disabled; None when they work
    agents: list[Agent]
    levels: list[Level]
    training_runs: list[str]
    max_turns: int


class Metric(Model):
    value: float | None  # None: not defined, e.g. turns to win with no wins
    ci: tuple[float, float] | None  # None: the metrics file has no interval for it


class ResultRow(Model):
    level: int
    agent: str
    agent_name: str
    run_id: str
    split: str
    n: int
    win_rate: Metric
    score: Metric
    turns_to_win: Metric
    invalid_rate: Metric
    ci_level: float
    source: str
    note: str | None


class Results(Model):
    sample: bool
    rows: list[ResultRow]


class Tile(Model):
    key: Literal["win_rate", "score", "turns_to_win", "invalid_rate"]
    label: str
    unit: Literal["percent", "number"]
    higher_is_better: bool
    before: Metric
    after: Metric


class Summary(Model):
    sample: bool
    level: int
    before: ResultRow
    after: ResultRow
    tiles: list[Tile]


class TrainPoint(Model):
    step: int
    mean_return: float
    win_rate: float


class ValPoint(Model):
    step: int
    win_rate: float


class Training(Model):
    sample: bool
    run_id: str
    level: int
    points: list[TrainPoint]
    validation: list[ValPoint]
    config: dict[str, int | float | str]
    source: str


class Turn(Model):
    index: int  # 0-based
    reasoning: str  # the reply without its command line
    command: str | None  # None: the reply had no command
    valid: bool
    valid_commands: list[str] | None  # what the agent could choose from on this turn, before acting
    observation: str
    score: int
    max_score: int
    reward: float | None  # None: not recorded
    outcome: Outcome | None  # set on the last turn only


class EpisodeSummary(Model):
    id: str  # unique across runs: <run_id>__<episode_id>
    run_id: str
    agent: str
    agent_name: str
    level: int
    game_seed: int
    rollout: int
    outcome: Outcome
    score: int
    max_score: int
    num_turns: int
    invalid_turns: int
    total_reward: float | None


class EpisodePage(Model):
    sample: bool
    total: int  # rows matching the filters, before paging
    limit: int
    offset: int
    items: list[EpisodeSummary]


class Episode(EpisodeSummary):
    sample: bool
    objective: str
    opening_observation: str
    turns: list[Turn]
    source: str


class NewGame(Model):
    agent: str
    level: int
    seed: int | None = None  # None: any game


class GameStarted(Model):
    session_id: str
    seed: int
    objective: str
    observation: str
    max_score: int
    valid_commands: list[str] | None


class HumanCommand(Model):
    command: str = Field(min_length=1, max_length=200)
