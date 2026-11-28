"""Write episodes to JSONL files and read them back.

Format: one JSON object per line; an episode is its turn lines followed by its summary line.
Many episodes can share one file.
"""

from __future__ import annotations

import json
from pathlib import Path

from fagent.rollout.schema import EpisodeRecord, SchemaError, TurnRecord, validate


def write_episode(path: Path, episode: EpisodeRecord) -> None:
    """Append one episode to a JSONL file.

    Contract
    - Appends (never overwrites): first one line per turn (TurnRecord.to_dict), in turn order,
      then one summary line (EpisodeRecord.summary_dict).
    - Every line is validated before anything is written; on SchemaError nothing is written.
    - Creates the parent directory if needed.
    - Every turn's episode_id must equal the episode's, else SchemaError.

    Tests: T1.4, test_write_validates
    Stuck? Ask the mentor: "stuck write_episode". Resources: PY-TEST
    """
    # MENTOR-WRITTEN (understanding mode)
    lines = [turn.to_dict() for turn in episode.turns] + [episode.summary_dict()]

    # Check everything first, so a bad episode leaves the file untouched.
    for turn in episode.turns:
        if turn.episode_id != episode.episode_id:
            raise SchemaError(
                f"turn {turn.turn} has episode_id {turn.episode_id!r}, episode is {episode.episode_id!r}"
            )
    if episode.num_turns != len(episode.turns):
        raise SchemaError(f"num_turns is {episode.num_turns} but the episode has {len(episode.turns)} turns")
    for line in lines:
        validate(line)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:  # append: many episodes share a file
        f.write("".join(json.dumps(line) + "\n" for line in lines))


def read_episodes(path: Path) -> list[EpisodeRecord]:
    """Read every episode in a JSONL file, in file order.

    Contract
    - Each line is validated. Turn lines collect until the summary line with the same
      episode_id closes the episode.
    - Raises SchemaError if: a turn's episode_id differs from the episode being collected,
      the summary's num_turns differs from the number of turn lines, or the file ends with
      turn lines that no summary closed.
    - Lossless: write_episode then read_episodes gives records equal to the originals.

    Edge cases to handle
    - Empty file -> [].
    - Blank trailing line.
    - Floats such as 0.1 or -1.2345678901234567 and lists of ints.

    Tests: T1.4
    Stuck? Ask the mentor: "stuck read_episodes". Resources: PY-TEST
    """
    # MENTOR-WRITTEN (understanding mode)
    episodes: list[EpisodeRecord] = []
    pending: list[TurnRecord] = []  # turns of the episode being collected
    current_id: str | None = None

    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            where = f"{path} line {lineno}"
            try:
                record = json.loads(raw)
                validate(record)
            except json.JSONDecodeError as e:
                raise SchemaError(f"{where}: not valid JSON ({e})") from e
            except SchemaError as e:
                raise SchemaError(f"{where}: {e}") from e

            if pending and record["episode_id"] != current_id:
                raise SchemaError(
                    f"{where}: episode {record['episode_id']!r} starts before {current_id!r} was closed"
                )
            if record["type"] == "turn":
                current_id = record["episode_id"]
                pending.append(TurnRecord.from_dict(record))
            else:  # summary line closes the episode
                if record["num_turns"] != len(pending):
                    raise SchemaError(
                        f"{where}: summary says {record['num_turns']} turns, file has {len(pending)}"
                    )
                episodes.append(EpisodeRecord.from_summary(record, pending))
                pending, current_id = [], None

    if pending:
        raise SchemaError(f"{path}: file ends inside episode {current_id!r} (no summary line)")
    return episodes
