# Handoff: UI phase U0 -> U1

Date: 2026-12-24 (**not closed**: the HTTP tests have not run)
Commit hash: TBD
Author: Claude (building agent)

## Status
- `pytest demo/tests`: 30 passed, 1 module skipped (`fagent` environment, laptop).
- The skipped module is `test_api_contract.py` (TU0.1, TU0.2, TU0.4, TU0.5, TU0.6): `fastapi` and `uvicorn` are not installed.
  **The HTTP routes have therefore never been run.** The code behind them is tested without HTTP.
- Passing: TU0.3. Also covered early, for the data layer and export: TU5.1, TU5.2 (the `sample` flag), TU5.3, and
  the import rule behind TU5.4 (no torch, textworld, yaml or numpy). The clean-environment part of TU5.4 has not been tried.

## What was built
- API code for every endpoint in plan 9.5, in `replay` and `mock` modes.
- Static export: 305 files, 3.5 MB, from the real level-1 results (300 games).
- Sample data: 36 games, 3 agents x 3 levels, one curve.

## Deviations from BUILD_PLAN.md
- **Static export** is new (`docs/demo_deployment.md`).
- **`data.py` reads real data already in U0**, not U5, so the export could use the level-1 results.
- **`python -m demo` starts in replay mode**, since live play is not built. It should become live in U3.
- **Sample recordings carry no `"sample": true`:** the frozen record schema rejects extra fields. They sit in `sample_trajectories/`, and their
  metrics and config files carry the flag, which is checked on load.
- **Episode ids** are `<run_id>__<episode_id>`, because every run uses the same episode ids.
- **`Turn.valid_commands`** is an extra field: the commands offered before that turn.

## For U1 and U2
- **No intervals for turns to win and invalid rate.** The metrics files have none, so `ci` is null. Plan 9.5 asks for one on each metric.
- **Null values to handle:** `reward` (random baseline: "not recorded"), `command` (no command), `turns_to_win.value` (no wins).
- **Static site:** `api/episodes.json` holds every row, so `api.js` must filter and page in the browser. Links must be relative.
- **Sample games** for the outcomes: `sample_trained_l1__L1_s1200000_r0` (won), `sample_untrained_l1__L1_s1200002_r0` (turn limit, with invalid
  turns), `sample_untrained_l1__L1_s1200003_r0` (lost).

## Known issues
- `demo/openapi.json` is missing; it needs `fastapi`.
- The random baseline is the 2026-11-27 run with the old goal text. `sources.json` carries a note that the API returns with its results.
- Live sessions have no 30-minute expiry or generation lock yet (U3). Mock mode keeps at most 20 sessions.

## First three steps
1. Install `demo/requirements.txt`, run `pytest demo/tests`, fix anything the HTTP tests find.
2. `python -m demo --write-openapi`.
3. Build U1: pages, timeline and Replay, against `--mock`.
