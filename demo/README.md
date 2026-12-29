# Agent Arena demo

An API over the recorded results, and an export of the same data as plain files for hosting without a server.
The web pages (plan phase U1) and live play with the model (U3) are not built yet.

Run everything from the repository root, in an environment where `fagent` is installed.

| Goal | Command |
|---|---|
| Install the server packages | `pip install -r demo/requirements.txt` |
| Serve the real results | `python -m demo` |
| Serve made-up sample data with scripted games | `python -m demo --mock` |
| Export the real results to `demo/dist/` | `python -m demo.export_static` |
| Run the tests | `pytest demo/tests` |
| Rebuild the sample data | `python -m demo.fixtures.make_fixtures` |

The server listens on http://127.0.0.1:8000; API documentation is at `/docs` (that page loads its scripts from the internet).
The export and most tests do not need the server packages. No GPU is needed for anything here.

## Adding a level or an agent

Copy the evaluation's `runs/<run_id>/` and `data/trajectories/<run_id>/` into place, then edit `sources.json`:

```json
{"level": 2, "name": "Level 2", "runs": {"random": "<run_id>", "untrained": "<run_id>", "trained": "<run_id>"}}
```

- Leave out an agent that has no result yet. It is then missing from the results, not shown as zero.
- A second adapter, such as the level-1 and level-2 ones, needs its own entry under `agents`.
- Add training runs under `training`, and change `headline` to pick the before and after shown on Overview.
- Restart the server or run the export again.

Loading stops with an error if a run is not from the test split, contains other games, or has a win rate that does not match its recorded games.

## Files

| File | Purpose |
|---|---|
| `sources.json` | Which runs the demo shows |
| `server/data.py` | Reads the runs; all checks are here |
| `server/schemas.py` | Every request and response shape |
| `server/routes.py`, `server/app.py` | HTTP endpoints |
| `server/mock.py` | Scripted games for `--mock` |
| `export_static.py` | Writes the static copy |
| `fixtures/` | Made-up sample data |

Hosting options and the checklist before publishing: `docs/demo_deployment.md`.
