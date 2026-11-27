# Mentor state

Mode: standard
Tests written by: mentor
Understanding-then-implement mode: Phase 0 (named by the human, 2026-11-27). Human explains → mentor grades correct / partially correct / incorrect with a hint → once correct, mentor implements (`# MENTOR-WRITTEN (understanding mode)`), runs tests, logs a one-liner in PROGRESSION.md.
Plan file: docs/BUILD_PLAN.md (kept in docs/ by choice, 2026-11-22)
Environment: conda env `fagent` (Python 3.11.18, TextWorld 1.7.0); the human manages it
Current phase: 0 — all 23 unit tests passing (2026-11-27); acceptance + handoff remaining

## Functions

- seeds_for — implemented (understanding mode), tests passing
- build_game — implemented (understanding mode), tests passing
- TextWorldEnv.__init__ — implemented (understanding mode), tests passing
- TextWorldEnv.reset — implemented (understanding mode), tests passing
- TextWorldEnv.step — implemented (understanding mode), tests passing
- TextWorldEnv.close — implemented (understanding mode)
- build_split — implemented (understanding mode), tests passing

## Phase 0 tests (validated against a throwaway reference, then deleted)

Fast (`pytest -m cpu`): T0.1, T0.2, T0.3, T0.4 (+ split edge cases), T0.5 (+ step-before-reset, missing file), T0.7, build_game failure, build_split skip, one-game walkthrough.
Slow (`pytest -m slow`): T0.6 (20 games, about 1 min).

## Open decisions due this phase

- None to approve. Handoff must record level-1 seed ranges in DECISIONS.md, the system packages needed, generation time per game, and `requirements.lock` from Kaggle.

## Notes for later phases

- At level 1, TextWorld reports max_score = 1 (score only on a win). Relevant to the Phase 3 reward (sparse) and the Phase 3 zero-variance check.

## Overrides

(none)

## Resource gaps

(none)
