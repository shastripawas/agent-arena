"""Save the API's read-only answers as files, so the pages work on GitHub Pages without a server.

    python -m demo.export_static                 # real results -> demo/dist/
    python -m demo.export_static --mock --out X  # sample data, for trying the pages

Writes api/health.json, api/summary.json, api/results.json, api/training/<run_id>.json,
api/episodes.json (every row) and api/episodes/<id>.json, plus a copy of demo/web/ once it exists.
Needs pydantic, not fastapi. Run it again after changing sources.json or the runs.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from pydantic import BaseModel

from demo.server.data import DEMO, DataError, Store

MARK = ".agent-arena-export"  # only folders holding this file are ever replaced
STATIC_REASON = "This is a static copy of the recorded results, so new games cannot be played here."
PRIVATE = re.compile(r"/home/|/Users/|[A-Za-z]:\\\\Users|[\w.+-]+@[\w-]+\.\w+")  # machine paths, e-mail addresses
SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")


def static_files(store: Store) -> dict[str, BaseModel]:
    """File path (relative to the site) -> the API answer it holds."""
    files: dict[str, BaseModel] = {
        "api/health.json": store.health("replay", STATIC_REASON),
        "api/summary.json": store.summary(),
        "api/results.json": store.results(),
        "api/episodes.json": store.episode_page(limit=None),
    }
    for run_id in store.training_runs:
        files[f"api/training/{_safe(run_id)}.json"] = store.training(run_id)
    for eid in store.episodes:
        files[f"api/episodes/{_safe(eid)}.json"] = store.episode(eid)
    return files


def export(store: Store, out: Path, web: Path = DEMO / "web") -> list[str]:
    """Write the site to `out`, replacing an earlier export. Returns the data files written."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not (out / MARK).is_file())):
        raise DataError(f"{out} exists and is not an earlier export; choose another folder")
    texts = {name: model.model_dump_json() for name, model in static_files(store).items()}
    for name, text in texts.items():
        if hit := PRIVATE.search(text):
            raise DataError(f"{name} contains what looks like private text: {hit.group()!r}")

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        if not (tmp / MARK).is_file():
            raise DataError(f"{tmp} exists and is not an unfinished export; move it away first")
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / MARK).touch()
    if web.is_dir():
        shutil.copytree(web, tmp, dirs_exist_ok=True)
    (tmp / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    for name, text in texts.items():
        path = tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return list(texts)


def _safe(name: str) -> str:
    if not SAFE_ID.fullmatch(name):
        raise DataError(f"{name!r} cannot be used as a file name")
    return name


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m demo.export_static", description="Export the demo as static files")
    p.add_argument("--mock", action="store_true", help="export the made-up sample data")
    p.add_argument("--out", type=Path, default=DEMO / "dist")
    args = p.parse_args()
    try:
        files = export(Store.fixtures() if args.mock else Store.real(), args.out)
    except DataError as e:
        p.error(str(e))
    size = sum((args.out / f).stat().st_size for f in files) / 1e6
    print(f"wrote {len(files)} data files ({size:.1f} MB) to {args.out}" + ("  [SAMPLE DATA]" if args.mock else ""))
    if not (DEMO / "web").is_dir():
        print("demo/web/ does not exist yet, so this export has data but no pages")


if __name__ == "__main__":
    main()
