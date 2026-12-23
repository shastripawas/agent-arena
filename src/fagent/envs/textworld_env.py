"""A thin, typed wrapper around one TextWorld game.

Every later component (runner, demo, evaluation) talks to games only through this
class, so it must report exactly what the game says and nothing more.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import textworld  # noqa: F401
import textworld.gym  # noqa: F401

# Infos every StepResult.info must contain.
INFO_KEYS: tuple[str, ...] = (
    "objective",  # str: the quest description
    "admissible_commands",  # list[str]: commands the game currently accepts
    "max_score",  # int: score reached on a win
    "won",  # bool
    "lost",  # bool
    "policy_commands",  # list[str]: a winning command sequence from the current state
)

# Interpreter commands that act outside the game world. save/restore go through one file per game in the
# working directory, so one rollout could load another's progress; script/transcript also write files there.
BLOCKED_WORDS: frozenset[str] = frozenset({"save", "restore", "restart", "quit", "script", "transcript"})
# Sent in place of a blocked command: the game answers that it does not know the verb, and the turn still counts.
REFUSED_COMMAND = "notacommand"


def is_blocked(command: str) -> bool:
    """True if any word of the command is in BLOCKED_WORDS, or it uses "q" (quit) as a verb.

    Every word is checked, not just the first, because the game runs chained commands
    ("look. save", "look then save"). "q" counts only at the start of a command: games have
    objects such as "type Q safe".
    """
    text = command.lower()
    if not BLOCKED_WORDS.isdisjoint(re.findall(r"[a-z0-9]+", text)):
        return True
    return any(re.match(r"\s*q\b", part) for part in re.split(r"[.,;\n]|\bthen\b", text))


@dataclass
class StepResult:
    """What the environment returns from reset() and step()."""

    observation: str  # text the game printed in response
    score: int  # the game's cumulative score so far (not the change on this step)
    done: bool  # True once the episode has ended: won, lost, or step limit reached
    info: dict[str, Any]  # at least every key in INFO_KEYS


class TextWorldEnv:
    """One TextWorld game, played one command at a time."""

    def __init__(self, game_path: str | Path, max_steps: int) -> None:
        """Prepare the game for play.

        Contract
        - Registers the game file with textworld.gym and creates its environment,
          requesting every info listed in INFO_KEYS.
        - An episode ends after at most `max_steps` calls to step().
        - Raises FileNotFoundError if game_path does not exist.
        - Does not start an episode; call reset() for that.

        Inputs / outputs
        - game_path: a `.z8` file made by build_game.
        - max_steps: the turn cap, normally `level.max_episode_steps`.

        Edge cases to handle
        - game_path given as str or as Path.
        - A path that does not exist.

        Tests: T0.5, T0.7
        Stuck? Ask the mentor: "stuck TextWorldEnv". Resources: TW-GYM, TW-README
        """
        # MENTOR-WRITTEN (understanding mode)
        path = Path(game_path)
        if not path.is_file():
            raise FileNotFoundError(f"no game file at {path}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        self.game_path = path
        self.max_steps = max_steps

        # By default TextWorld returns only text; every extra must be requested.
        request = textworld.EnvInfos(**{key: True for key in INFO_KEYS})
        env_id = textworld.gym.register_game(
            str(path), request_infos=request, max_episode_steps=max_steps
        )
        # batch_size 1 (the default): the game runs inside this process, no worker.
        self._env = textworld.gym.make(env_id)
        self._started = False

    def reset(self) -> StepResult:
        """Start (or restart) an episode.

        Contract
        - observation is the game's opening text; score is 0; done is False.
        - info contains every key in INFO_KEYS with the types noted there.
        - Calling reset() again starts a fresh episode: the step limit counts from zero.

        Edge cases to handle
        - reset() after an episode ended by the step limit.

        Tests: T0.5, T0.7
        Stuck? Ask the mentor: "stuck reset". Resources: TW-GYM, TW-NOTEBOOKS
        """
        # MENTOR-WRITTEN (understanding mode)
        if self._env is None:
            raise RuntimeError("environment is closed")
        # The gym env restarts the game and its own step counter.
        observation, info = self._env.reset()
        self._started = True
        return StepResult(observation=observation, score=0, done=False, info=dict(info))

    def step(self, command: str) -> StepResult:
        """Send one command to the game.

        Contract
        - Returns the game's reply, its cumulative score (an int), done, and info
          containing every key in INFO_KEYS.
        - done is True when the game is won, lost, or after `max_steps` step() calls
          since the last reset(), and False otherwise.
        - Calling step() before reset() raises RuntimeError.
        - Interpreter commands (is_blocked) never reach the game: they get its unknown-verb
          reply and use up a turn.

        Inputs / outputs
        - command: one text command, e.g. "open fridge".
        - returns: a StepResult.

        Edge cases to handle
        - A command the game does not understand (it still uses a turn).
        - The step on which the limit is reached.

        Tests: T0.5, T0.6, T0.7, test_env.py::test_save_restore_blocked
        Stuck? Ask the mentor: "stuck step". Resources: TW-GYM, TW-NOTEBOOKS
        """
        # MENTOR-WRITTEN (understanding mode)
        if not self._started:
            raise RuntimeError("call reset() before step()")
        if is_blocked(command):
            command = REFUSED_COMMAND
        # The gym env sets done on won, lost, or max_episode_steps reached.
        observation, score, done, info = self._env.step(command)
        return StepResult(
            observation=observation,
            score=int(score),  # cumulative game score, not the change on this step
            done=bool(done),
            info=dict(info),
        )

    def close(self) -> None:
        """Release the game process. Safe to call more than once, or before reset().

        Tests: none (used by fixtures for cleanup)
        """
        # MENTOR-WRITTEN (understanding mode)
        if self._env is not None:
            self._env.close()
            self._env = None
        self._started = False
