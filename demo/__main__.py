"""Start the demo server.

    python -m demo                  # real recorded results, no new games (same as --replay-only for now)
    python -m demo --mock           # made-up sample data, scripted games
    python -m demo --write-openapi  # save demo/openapi.json and exit
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m demo", description="Agent Arena demo server")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--mock", action="store_true", help="sample data and scripted games")
    g.add_argument("--replay-only", action="store_true", help="recorded results only (the default until live play is built)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--write-openapi", action="store_true", help="save demo/openapi.json and exit")
    args = p.parse_args()

    try:
        import uvicorn

        from demo.server.app import create_app
    except ModuleNotFoundError as e:
        if e.name not in ("fastapi", "uvicorn"):
            raise
        p.error(f"{e.name} is not installed; run: pip install -r demo/requirements.txt")
    from demo.server.data import DEMO, DataError

    try:
        app = create_app("mock" if args.mock or args.write_openapi else "replay")
    except DataError as e:
        p.error(f"cannot load the results: {e}")
    if args.write_openapi:
        out = DEMO / "openapi.json"
        out.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
        return
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
