# Progression

What exists, where it lives, and what to import it for. One line per function or class.
Entries are added in phases run in understanding-then-implement mode, once the human's
understanding of a function is graded correct and the function is implemented.

## Plumbing (already in place)

- `utils.config.load_level`: reads `configs/games/level_N.yaml` into a `LevelConfig`; import whenever code needs a level's settings or seed ranges.
- `utils.config.LevelConfig` / `SeedRange`: typed level settings (world size, objects, quest length, step cap, split ranges); import for type hints and to build test configs.
- `utils.config.SPLITS`: the split names `("train", "val", "test")`.

## Phase 0: environment (understanding-then-implement mode)

- `envs.splits.seeds_for`: returns the `range` of seeds for train/val/test of a level (from `configs/games/level_N.yaml`); raises ValueError on unknown split or overlapping ranges. Import it wherever code needs "which games belong to this split".
- `envs.generate.build_game`: builds one game from a `LevelConfig` and a seed by running `tw-make custom`, stores it as `out_dir/seed_<seed>.z8`, returns that path; RuntimeError if tw-make fails. Import it to create a game file.
- `envs.textworld_env.TextWorldEnv`: loads an existing `.z8` through `textworld.gym` (in-process), requesting all `INFO_KEYS`; `reset()` / `step(cmd)` return a `StepResult`; `close()` frees it. Import it to play any game; every later component (runner, eval, demo) goes through it.
- `envs.textworld_env.StepResult`: `observation` (text), `score` (cumulative), `done` (won/lost/step limit), `info` (the six INFO_KEYS). Import for type hints.
- `envs.textworld_env.INFO_KEYS`: the six extra infos requested from TextWorld (objective, admissible_commands, max_score, won, lost, policy_commands).
- `envs.generate.build_split`: builds every game of one split (seeds from `seeds_for`) into `out_dir`, skipping seeds whose `.z8` already exists; returns all the split's paths in seed order. Import it to generate a whole split, e.g. `data/games/level_1/train`.
- `scripts/make_games.py`: CLI that generates a level's splits with `build_split` into `data/games/level_N/<split>/`, checks every walkthrough wins, and writes timings + unwinnable seeds to `runs/phase0_games/level_N.json` for the handoff.
