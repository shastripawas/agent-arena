"""The HTTP endpoints. Thin on purpose: data.py and the engine do the work."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from demo.server import schemas as S
from demo.server.data import Store
from demo.server.mock import MockEngine


def build_router(store: Store, mode: str, live_reason: str | None, engine: MockEngine | None) -> APIRouter:
    r = APIRouter(prefix="/api")

    def live() -> MockEngine:
        if engine is None:
            raise HTTPException(503, live_reason)
        return engine

    @r.get("/health")
    def health() -> S.Health:
        return store.health(mode, live_reason)

    @r.get("/summary")
    def summary() -> S.Summary:
        return store.summary()

    @r.get("/results")
    def results() -> S.Results:
        return store.results()

    @r.get("/training/{run_id}")
    def training(run_id: str) -> S.Training:
        return store.training(run_id)

    @r.get("/episodes")
    def episodes(
        agent: str | None = None, level: int | None = None, outcome: S.Outcome | None = None,
        limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
    ) -> S.EpisodePage:
        return store.episode_page(agent, level, outcome, limit, offset)

    @r.get("/episodes/{episode_id}")
    def episode(episode_id: str) -> S.Episode:
        return store.episode(episode_id)

    @r.post("/games", status_code=201)
    def start(req: S.NewGame) -> S.GameStarted:
        return live().start(req)

    @r.post("/games/{sid}/turn")
    def agent_turn(sid: str) -> StreamingResponse:
        events = live().agent_turn(sid)
        return StreamingResponse((json.dumps(e) + "\n" for e in events), media_type="application/x-ndjson")

    @r.post("/games/{sid}/human")
    def human_turn(sid: str, req: S.HumanCommand) -> S.Turn:
        return live().human_turn(sid, req.command)

    @r.delete("/games/{sid}", status_code=204)
    def end(sid: str) -> Response:
        live().end(sid)
        return Response(status_code=204)

    return r
