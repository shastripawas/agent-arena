"""The static export equals the API's answers and never overwrites a folder it did not make."""

from __future__ import annotations

import json

import pytest

from demo.export_static import MARK, export, static_files
from demo.server import schemas as S
from demo.server.data import DataError

pytestmark = pytest.mark.cpu


def check(store, out):
    names = export(store, out)
    assert set(names) == set(static_files(store))
    read = lambda name: (out / name).read_text()  # noqa: E731
    health = S.Health.model_validate_json(read("api/health.json"))
    assert health.mode == "replay" and health.live_reason and health.sample == store.sample
    assert S.Results.model_validate_json(read("api/results.json")) == store.results()
    assert S.Summary.model_validate_json(read("api/summary.json")) == store.summary()
    for run_id in store.training_runs:
        assert S.Training.model_validate_json(read(f"api/training/{run_id}.json")) == store.training(run_id)
    page = S.EpisodePage.model_validate_json(read("api/episodes.json"))
    assert page.total == len(page.items) == len(store.episodes)
    for row in page.items:  # every row links to a file holding that game
        assert S.Episode.model_validate_json(read(f"api/episodes/{row.id}.json")) == store.episode(row.id)
    assert (out / ".nojekyll").is_file()


def test_export_sample(sample, tmp_path):
    check(sample, tmp_path / "site")


def test_export_real(real, tmp_path):
    out = tmp_path / "site"
    check(real, out)
    text = (out / "api" / "episodes" / f"{next(iter(real.episodes))}.json").read_text()
    assert not {"prompt", "action_token_ids", "old_logprobs"} & set(json.loads(text)["turns"][0])
    assert sum(p.stat().st_size for p in out.rglob("*.json")) < 20e6


def test_reexport_removes_stale_files(sample, tmp_path):
    out = tmp_path / "site"
    export(sample, out)
    (out / "api" / "old.json").write_text("{}")
    export(sample, out)
    assert not (out / "api" / "old.json").exists()


def test_refuses_foreign_folder(sample, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(DataError, match="not an earlier export"):
        export(sample, tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "mine" and not (tmp_path / MARK).exists()


def test_copies_web_pages(sample, tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<p>hi</p>")
    export(sample, tmp_path / "site", web=web)
    assert (tmp_path / "site" / "index.html").read_text() == "<p>hi</p>"


def test_refuses_private_text(sample, tmp_path, monkeypatch):
    monkeypatch.setitem(sample.src, "notes", {})
    note = sample.rows[0].model_copy(update={"note": "see /home/someone/x"})
    monkeypatch.setattr(sample, "rows", [note, *sample.rows[1:]])
    with pytest.raises(DataError, match="private"):
        export(sample, tmp_path / "site")
    assert not (tmp_path / "site").exists()
