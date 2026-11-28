# Handoff: Phase 0 -> Phase 1

Date: 2026-11-27
Commit hash: ba7900e (plus uncommitted: exclude_seeds, requirements.lock, this file)
Author: <human>

## Status
- Unit tests: 23/23 passed, command used: `pytest tests/phase0_env -q` (fast suite `pytest -m cpu`: 22/22 in about 20 s; T0.6 slow: 1/1 in about 60 s)
- Acceptance tests: none defined for Phase 0. Game generation and walkthrough check: `runs/phase0_games/level_1.json`
- T0.1 verified locally (Linux, conda, Python 3.11.18). **Not yet verified on Kaggle or Colab** (deferred, see Deviations).

## Numbers that matter
| Split | Seeds | Games | Generation time | Walkthrough wins |
|---|---|---|---|---|
| train | 1000000–1000199 | 200 | 2.72 s/game | 199/200 (1000183: walkthrough fails, game winnable) |
| val | 1100000–1100049 | 50 | 2.71 s/game | 50/50 |
| test | 1200000–1200099 | 100 | 2.75 s/game | 100/100 |

Raw file: `runs/phase0_games/level_1.json`. At level 1, `max_score = 1` (the game scores only on a win).

## What was built
- `src/fagent/envs/splits.py`: `seeds_for` (mentor-written, understanding mode)
- `src/fagent/envs/generate.py`: `build_game`, `build_split` (mentor-written, understanding mode)
- `src/fagent/envs/textworld_env.py`: `StepResult`, `INFO_KEYS`, `TextWorldEnv` (mentor-written, understanding mode)
- `src/fagent/utils/config.py`: YAML → `LevelConfig` (plumbing), now with `exclude_seeds`
- `configs/games/level_1.yaml`; `scripts/make_games.py`; `tests/phase0_env/*`; notebooks; `requirements.txt`, `requirements.lock`, `pyproject.toml`

## Deviations from BUILD_PLAN.md
- `BUILD_PLAN.md` stays in `docs/` (human, 2026-11-22).
- Phase 0 run in understanding-then-implement mode: functions written by the mentor after the human's explanation was graded (human, 2026-11-27).
- T0.1 on Kaggle/Colab deferred; `requirements.lock` is from the local env, not Kaggle (approval pending).

## Decisions made this phase
Level-1 settings, seed ranges, exclusion of 1000183, Kaggle deferral. Copied into DECISIONS.md? yes (approval pending)

## Known issues and risks
- **Name clashes in generated games** (medium): an object called "X" next to "type X X" makes the parser ask "Which do you mean" and stalls. Found in 1/350 games via the walkthrough. Seed 1000183 is still winnable ("take type X key" works; "take type X key from locker" and answering "locker" to the question do not), so wording alone decides success. An LLM may hit this more often by using short names. Watch for it in Phase 2's failure list.
- **Observation clutter** (low): each reply ends with the prompt and status line (`>  -= Room =-0/2`), and `reset()` text starts with an ASCII banner. Consider cleaning before it goes into the prompt (Phase 1, `build_prompt`).
- **Excluded seeds are not filtered by `seeds_for`** (medium): split ranges include 1000183. Anything that lists games to play (Phase 1 runner/eval) must skip `level.exclude_seeds`.
- **Kaggle install unverified** (medium): run the Kaggle notebook's first cells before the first Kaggle GPU session.

## Compute used
No GPU. Game generation: about 16 min CPU for 350 games (single process).

## Where things live
- Games: `data/games/level_1/{train,val,test}/seed_<seed>.z8` (git-ignored; rebuild with `python scripts/make_games.py`)
- Generation summary: `runs/phase0_games/level_1.json`

## First three steps for the next phase
1. Scaffold Phase 1 (`agent/`, `rollout/`, `eval/metrics.py`, configs, tests T1.1–T1.8).
2. Implement parser → history → prompt → policies → schema/recorder → runner → metrics.
3. Run A1.1: `RandomPolicy` on the 100 level-1 test games → `runs/random_baseline/metrics.json`.
