"""The scripted engine behind --mock, without HTTP."""

from __future__ import annotations

import pytest

from demo.server import schemas as S
from demo.server.data import NotFound
from demo.server.mock import HUMAN_REPLY, MAX_SESSIONS, GameOver, MockEngine

pytestmark = pytest.mark.cpu


def test_plays_a_whole_game(sample):
    engine = MockEngine(sample)
    game = engine.start(S.NewGame(agent="untrained", level=1))
    ep = next(e for e in sample.episodes.values() if e.agent == "untrained" and e.level == 1)
    assert (game.objective, game.seed) == (ep.objective, ep.game_seed)
    for t in ep.turns:
        events = list(engine.agent_turn(game.session_id))
        kinds = [e["type"] for e in events]
        assert kinds == ["thinking"] * (len(kinds) - 4) + ["command", "observation", "reward", "done"]
        assert "".join(e["text"] for e in events if e["type"] == "thinking") == t.reasoning
        assert events[-1]["outcome"] == t.outcome
    with pytest.raises(GameOver):
        engine.agent_turn(game.session_id)


def test_human_turn_changes_nothing(sample):
    engine = MockEngine(sample)
    sid = engine.start(S.NewGame(agent="trained", level=1)).session_id
    list(engine.agent_turn(sid))
    turn = engine.human_turn(sid, "dance")
    assert (turn.observation, turn.score, turn.index) == (HUMAN_REPLY, 1, 1)


def test_sessions_are_bounded_and_end(sample):
    engine = MockEngine(sample)
    ids = [engine.start(S.NewGame(agent="trained", level=1)).session_id for _ in range(MAX_SESSIONS + 1)]
    assert len(engine.sessions) == MAX_SESSIONS and ids[0] not in engine.sessions
    engine.end(ids[-1])
    for sid in (ids[-1], "nope"):
        with pytest.raises(NotFound):
            engine.agent_turn(sid)
    with pytest.raises(NotFound):
        engine.start(S.NewGame(agent="nobody", level=1))
