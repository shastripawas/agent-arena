"""The HTTP layer: TU0.1, TU0.2, TU0.4, TU0.5, TU0.6. Skipped until fastapi and uvicorn are installed."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402

from demo.server import schemas as S  # noqa: E402
from demo.server.app import create_app  # noqa: E402
from demo.server.data import REPO  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def mock(sample):
    return TestClient(create_app("mock", sample))


@pytest.fixture(scope="module")
def replay(sample):
    return TestClient(create_app("replay", sample))


def test_health_modes(mock, replay, real):
    assert {k: mock.get("/api/health").json()[k] for k in ("mode", "sample")} == {"mode": "mock", "sample": True}
    assert replay.get("/api/health").json()["mode"] == "replay"
    h = TestClient(create_app("replay", real)).get("/api/health").json()
    assert (h["mode"], h["sample"]) == ("replay", False) and h["live_reason"]


def test_contract_shapes(mock, sample):
    eid = next(iter(sample.episodes))
    for path, model in {
        "/api/health": S.Health, "/api/summary": S.Summary, "/api/results": S.Results,
        "/api/training/sample_training": S.Training, "/api/episodes": S.EpisodePage, f"/api/episodes/{eid}": S.Episode,
    }.items():
        r = mock.get(path)
        assert r.status_code == 200, path
        model.model_validate_json(r.text)
    page = mock.get("/api/episodes", params={"agent": "trained", "level": 1, "outcome": "won", "limit": 2}).json()
    assert (page["total"], len(page["items"])) == (4, 2)


def test_stream_event_order(mock):
    sid = mock.post("/api/games", json={"agent": "trained", "level": 1}).json()["session_id"]
    r = mock.post(f"/api/games/{sid}/turn")
    assert r.headers["content-type"].startswith("application/x-ndjson")
    kinds = [json.loads(line)["type"] for line in r.text.splitlines()]
    assert kinds == ["thinking"] * (len(kinds) - 4) + ["command", "observation", "reward", "done"] and len(kinds) > 4
    S.Turn.model_validate_json(mock.post(f"/api/games/{sid}/human", json={"command": "look"}).text)
    assert mock.delete(f"/api/games/{sid}").status_code == 204
    assert mock.post(f"/api/games/{sid}/turn").status_code == 404


def test_errors(mock, replay):
    for r in (mock.post("/api/games/nope/turn"), mock.get("/api/episodes/nope"), mock.get("/api/training/nope")):
        assert r.status_code == 404 and r.json()["detail"]
    sid = mock.post("/api/games", json={"agent": "trained", "level": 1}).json()["session_id"]
    assert mock.post(f"/api/games/{sid}/human", json={"command": "x" * 201}).status_code == 422
    assert mock.get("/api/episodes", params={"outcome": "maybe"}).status_code == 422
    for _ in range(5):
        mock.post(f"/api/games/{sid}/turn")
    assert mock.post(f"/api/games/{sid}/turn").status_code == 409
    r = replay.post("/api/games", json={"agent": "trained", "level": 1})
    assert r.status_code == 503 and "Replay only" in r.json()["detail"]


def test_one_command_start():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "demo", "--mock", "--port", str(port)], cwd=REPO,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                    assert json.load(r)["mode"] == "mock"
                    return
            except OSError:
                time.sleep(0.2)
        pytest.fail("no answer within 10 seconds")
    finally:
        p.terminate()
        p.wait(5)
