"""The trajectory record format: one record per turn, one summary per episode.

Recordings are the only thing training, evaluation and the demo ever read, so the format is
checked on write and on read. It is frozen at the Phase 1 handoff; changes need a version bump.
Fields follow the project guide §7, plus action_token_ids and old_logprobs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1

# Field name -> allowed JSON types. "int" never accepts bool; "float" accepts int or float
# (never bool); "null" means None is allowed. "list[dict]", "list[int]", "list[float]" check
# every element.
TURN_FIELDS: dict[str, tuple[str, ...]] = {
    "type": ("str",),  # always "turn"
    "schema_version": ("int",),
    "episode_id": ("str",),
    "game_seed": ("int",),
    "level": ("int",),
    "rollout": ("int",),  # which of the repeated attempts at this game (0..G-1)
    "turn": ("int",),  # 0-based
    "prompt": ("list[dict]",),  # chat messages exactly as given to the policy
    "model_output": ("str",),  # raw policy text
    "command": ("str", "null"),  # None when the output had no valid command
    "valid": ("bool",),
    "observation": ("str",),  # game reply, or the invalid-output feedback
    "score": ("int",),  # cumulative game score after this turn
    "max_score": ("int",),
    "reward": ("float", "null"),  # None until Phase 3 wires the reward in
    "done": ("bool",),
    "history_truncated": ("bool",),  # True if History.render dropped turns for this prompt
    "action_token_ids": ("list[int]",),  # empty for non-LLM policies
    "old_logprobs": ("list[float]",),  # empty for non-LLM policies
}

EPISODE_FIELDS: dict[str, tuple[str, ...]] = {
    "type": ("str",),  # always "episode"
    "schema_version": ("int",),
    "episode_id": ("str",),
    "game_seed": ("int",),
    "level": ("int",),
    "rollout": ("int",),
    "policy": ("str",),  # policy name, later also the checkpoint id
    "num_turns": ("int",),
    "invalid_turns": ("int",),
    "final_score": ("int",),
    "max_score": ("int",),
    "won": ("bool",),
    "lost": ("bool",),
    "total_reward": ("float", "null"),
}


class SchemaError(ValueError):
    """A record does not match the schema."""


@dataclass
class TurnRecord:
    episode_id: str
    game_seed: int
    level: int
    rollout: int
    turn: int
    prompt: list[dict[str, str]]
    model_output: str
    command: str | None
    valid: bool
    observation: str
    score: int
    max_score: int
    reward: float | None
    done: bool
    history_truncated: bool
    action_token_ids: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict including "type" and "schema_version"."""
        return {"type": "turn", "schema_version": SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TurnRecord":
        """Validate, then build. Raises SchemaError."""
        validate(d)
        return cls(**{k: v for k, v in d.items() if k not in ("type", "schema_version")})


@dataclass
class EpisodeRecord:
    episode_id: str
    game_seed: int
    level: int
    rollout: int
    policy: str
    num_turns: int
    invalid_turns: int
    final_score: int
    max_score: int
    won: bool
    lost: bool
    total_reward: float | None
    turns: list[TurnRecord] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        """JSON-ready summary line (without the turns), including "type" and "schema_version"."""
        d = asdict(self)
        d.pop("turns")
        return {"type": "episode", "schema_version": SCHEMA_VERSION, **d}

    @classmethod
    def from_summary(cls, d: dict[str, Any], turns: list[TurnRecord]) -> "EpisodeRecord":
        """Validate the summary line, then build with the given turns. Raises SchemaError."""
        validate(d)
        return cls(**{k: v for k, v in d.items() if k not in ("type", "schema_version")}, turns=turns)


def validate(record: dict[str, Any]) -> None:
    """Check one JSON record (a turn line or an episode summary line) against the schema.

    Contract
    - record["type"] selects the field table: "turn" -> TURN_FIELDS, "episode" -> EPISODE_FIELDS.
      A missing or unknown type raises SchemaError.
    - Every field in the table must be present with an allowed type (see the comment above
      TURN_FIELDS for what each type name accepts). Extra fields are an error too.
    - schema_version must equal SCHEMA_VERSION.
    - Returns None when valid; raises SchemaError naming the first bad field otherwise.

    Edge cases to handle
    - True/False where an int is expected (bool is a subclass of int in Python).
    - An int where a float is expected (allowed: JSON writes 0.0 as 0 in some tools).
    - None in a field that does not allow null.
    - A list field containing one element of the wrong type.

    Tests: T1.5
    Stuck? Ask the mentor: "stuck validate". Resources: GUIDE-PROJECT
    """
    # MENTOR-WRITTEN (understanding mode)
    if not isinstance(record, dict):
        raise SchemaError(f"record must be a dict, got {type(record).__name__}")
    kind = record.get("type")
    table = {"turn": TURN_FIELDS, "episode": EPISODE_FIELDS}.get(kind)
    if table is None:
        raise SchemaError(f"unknown record type {kind!r}; expected 'turn' or 'episode'")

    for name in table:
        if name not in record:
            raise SchemaError(f"{kind} record is missing field '{name}'")
    extra = sorted(set(record) - set(table))
    if extra:
        raise SchemaError(f"{kind} record has unknown field(s) {extra}")

    for name, allowed in table.items():
        value = record[name]
        if not any(_matches(value, kind_name) for kind_name in allowed):
            raise SchemaError(
                f"{kind} field '{name}' has {type(value).__name__} value {value!r:.60}; "
                f"allowed: {', '.join(allowed)}"
            )
    if record["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(
            f"schema_version {record['schema_version']} != supported {SCHEMA_VERSION}"
        )


def _matches(value: Any, kind: str) -> bool:
    """Does value fit one type name from the field tables?"""
    # MENTOR-WRITTEN (understanding mode)
    # bool is a subclass of int in Python, so it must be excluded explicitly.
    if kind == "null":
        return value is None
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind.startswith("list[") and kind.endswith("]"):
        inner = kind[5:-1]
        if not isinstance(value, list):
            return False
        if inner == "dict":
            return all(isinstance(v, dict) for v in value)
        return all(_matches(v, inner) for v in value)
    raise ValueError(f"unknown type name in schema table: {kind}")
