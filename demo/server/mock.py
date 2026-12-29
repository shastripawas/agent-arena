"""Scripted live games for --mock: the fixture episodes, played back through the live-game interface.

The game does not react to typed commands here; it says so. The real engine (plan phase U3) replaces
this class and keeps its methods and event order.
"""

from __future__ import annotations

import re
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator

from demo.server import schemas as S
from demo.server.data import NotFound, Store

MAX_SESSIONS = 20
HUMAN_REPLY = "Sample mode: the game does not react to typed commands."


@dataclass
class Session:
    episode: S.Episode
    next_turn: int = 0  # position in the script
    played: int = 0  # turns shown so far, typed ones included
    score: int = 0

    @property
    def over(self) -> bool:
        return self.next_turn >= len(self.episode.turns)


class GameOver(RuntimeError):
    """The game has already ended."""


class MockEngine:
    def __init__(self, store: Store):
        if not store.sample:
            raise ValueError("the mock engine only plays sample data")
        self.store = store
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()

    def start(self, req: S.NewGame) -> S.GameStarted:
        for e in self.store.episodes.values():
            if e.agent == req.agent and e.level == req.level and req.seed in (None, e.game_seed):
                break
        else:
            raise NotFound(f"no sample game for agent {req.agent!r}, level {req.level}, seed {req.seed}")
        while len(self.sessions) >= MAX_SESSIONS:
            self.sessions.popitem(last=False)  # oldest first
        sid = uuid.uuid4().hex
        self.sessions[sid] = Session(e)
        return S.GameStarted(
            session_id=sid, seed=e.game_seed, objective=e.objective, observation=e.opening_observation,
            max_score=e.max_score, valid_commands=e.turns[0].valid_commands,
        )

    def _session(self, sid: str) -> Session:
        if sid not in self.sessions:
            raise NotFound(f"no game session {sid!r}; it may have expired")
        return self.sessions[sid]

    def agent_turn(self, sid: str) -> Iterator[dict]:
        """Events of one turn: thinking (many), command, observation, reward, done.

        Checks the session before returning, so errors surface before the stream starts.
        """
        s = self._session(sid)
        if s.over:
            raise GameOver("this game has ended")
        t = s.episode.turns[s.next_turn]
        s.next_turn += 1
        s.played += 1
        s.score = t.score
        following = None if s.over else s.episode.turns[s.next_turn].valid_commands
        return iter(
            [{"type": "thinking", "text": w} for w in re.findall(r"\s*\S+\s*", t.reasoning)]
            + [
                {"type": "command", "text": t.command, "valid": t.valid},
                {"type": "observation", "text": t.observation, "score": t.score, "valid_commands": following},
                {"type": "reward", "value": t.reward},
                {"type": "done", "outcome": t.outcome},
            ]
        )

    def human_turn(self, sid: str, command: str) -> S.Turn:
        s = self._session(sid)
        if s.over:
            raise GameOver("this game has ended")
        now = s.episode.turns[s.next_turn]
        turn = S.Turn(
            index=s.played, reasoning="", command=command, valid=True, valid_commands=now.valid_commands,
            observation=HUMAN_REPLY, score=s.score, max_score=now.max_score, reward=None, outcome=None,
        )
        s.played += 1
        return turn

    def end(self, sid: str) -> None:
        self._session(sid)
        del self.sessions[sid]
