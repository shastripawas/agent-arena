# Handoff: Phase 1 -> Phase 2

Date: 2026-11-27
Commit hash: <to fill after commit>
Author: <human>

## Status
- Unit tests: Phase 1 74/74 (73 fast + T1.6 slow); whole fast suite 95/95. Commands: `pytest -m cpu -q`, `pytest tests/phase1_loop -m slow -q`
- Acceptance tests:
  - A1.1: done. `RandomPolicy` on the 100 level-1 test games → `runs/random_baseline/metrics.json`, trajectories `data/trajectories/random_baseline/episodes.jsonl`

## Numbers that matter

Random floor, level 1, test split (100 games, 1 rollout each, 50-turn cap, valid commands shown):

| Metric | Value | 95% interval |
|---|---|---|
| Win rate | 0.27 | [0.19, 0.36] |
| Mean normalised score | 0.30 | [0.215, 0.39] |
| Mean turns on wins | 31.1 | — |
| Invalid-command rate | 0.00 (random always emits a `COMMAND:` line) | — |

- End reasons: 27 won, 73 hit the turn cap, 0 lost.
- `max_score` is 1 on 93 test games and 2 on 7 (one intermediate point); 6 random episodes earned that point without winning.
- Loop overhead without a model: 0.0032 s/turn (4489 turns in 14.4 s).
- Sanity check: `WalkthroughPolicy` on val wins 50/50 in 3.9 turns on average.

## What was built
- `envs/games.py`: `game_paths` (excluded seeds removed, missing games an error)
- `agent/parser.py`, `agent/history.py`, `agent/prompt.py`, `agent/policies.py` (Random, Walkthrough, `Policy` interface, `PolicyOutput`)
- `rollout/schema.py` (TurnRecord, EpisodeRecord, validate; SCHEMA_VERSION 1), `rollout/recorder.py`, `rollout/runner.py`
- `eval/metrics.py`: `summarise`, `bootstrap_ci`
- `configs/prompt.yaml`, `configs/eval.yaml`; `utils/config.py` loaders for them
- `scripts/run_eval.py`; `tests/phase1_loop/*`
- All function bodies mentor-written in understanding mode (see LEARNING_LOG.md for the gaps filled)

## Deviations from BUILD_PLAN.md
- Phase run in understanding-then-implement mode (human, 2026-11-27).
- History budget is in words (`count_words`) for Phase 1; Phase 2 must switch `RolloutConfig.count_tokens` to the tokenizer and re-tune `history_budget`.
- Added `envs/games.py` (not in the layout) so no run can include an excluded seed.

## Decisions made this phase
- Open decision 1, admissible commands in the prompt: `show_admissible: true` at level 1 (plan default). Approved by human 2026-11-28.
- Record schema frozen at version 1 (fields in `rollout/schema.py`; `reward` included now as null so Phase 3 needs no version bump). Approved by human 2026-11-28.
Copied into DECISIONS.md? yes

## Known issues and risks
- Observation clutter (medium for Phase 2): the opening observation starts with an ASCII banner and every reply ends with the prompt and status line (`>  -= Room =-0/2`). It goes into the prompt as-is. Decide in Phase 2 whether to clean it (a prompt-side change in `build_prompt`/runner, not the env).
- Random never produces invalid output, so the invalid-turn path is only exercised by tests (T1.7), not by A1.1. First real exercise: Phase 2 LLM baseline.
- Name clashes ("locker" vs "type X locker") can make sensible commands fail; watch in the Phase 2 failure taxonomy.

## Compute used
No GPU. A1.1: 14 s CPU.

## Where things live
- Random baseline: `runs/random_baseline/{metrics,config}.json`, `data/trajectories/random_baseline/episodes.jsonl`
- Games: `data/games/level_1/{train,val,test}/`

## First three steps for the next phase
1. On the 4090 workstation: clone, `conda create`, `pip install -r requirements.txt && pip install -e .`, `pytest -m cpu`, `python scripts/make_games.py` (about 15 min) or copy `data/games/`.
2. Scaffold Phase 2: `model/load.py`, `model/logprobs.py`, `LLMPolicy`; print Qwen3.5-2B module names before choosing LoRA targets.
3. Run A2.1 (untrained model on the 100 test games) and A2.2 (seconds per turn) on the 4090.
