"""App factory: picks the data, adds the routes, error messages and (once built) the web pages."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from demo.server.data import DEMO, NotFound, Store
from demo.server.mock import GameOver, MockEngine
from demo.server.routes import build_router

REPLAY_REASON = "Replay only: no model is loaded, so new games cannot be played here."


def create_app(mode: str = "replay", store: Store | None = None) -> FastAPI:
    """mode "mock": sample data and scripted games. mode "replay": real recorded results, no new games."""
    if mode not in ("mock", "replay"):
        raise ValueError(f"mode {mode!r} is not built yet")
    if store is None:
        store = Store.fixtures() if mode == "mock" else Store.real()
    engine = MockEngine(store) if mode == "mock" else None

    app = FastAPI(title="Agent Arena", version="0.1.0")

    @app.exception_handler(NotFound)
    def not_found(_: Request, e: NotFound) -> JSONResponse:
        return JSONResponse({"detail": e.args[0]}, status_code=404)

    @app.exception_handler(GameOver)
    def game_over(_: Request, e: GameOver) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, status_code=409)

    app.include_router(build_router(store, mode, REPLAY_REASON if engine is None else None, engine))
    if (DEMO / "web" / "index.html").is_file():
        app.mount("/", StaticFiles(directory=DEMO / "web", html=True), name="web")
    return app
