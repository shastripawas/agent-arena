# Handoff: Phase 4 -> Phase 5

Date: 2026-12-24, updated 2026-12-29 (written by the mentor; approved by the human 2026-12-29)
Commit hash: TBD (closing commit)
Author: shastripawas (mentor-drafted)

## Status
**Exit criteria met:** test win rate rose from 0.73 [0.64, 0.82] to 0.99 [0.97, 1.00]; the intervals do not overlap.

- Unit tests: 212 fast tests pass, 6 deselected (`pytest -m "not gpu and not slow" -q`, laptop, 2026-12-24), including
  T4.1–T4.9. `test_install` was run separately because the first run did not have the conda env on PATH.
- GPU tests (`tests/phase4_grpo/test_gpu.py`, workstation):
  - Batched vs per-turn scoring: **pass** (output received 2026-12-29). 193 tokens, mean |diff| 7.84e-04 (limit 1e-2),
    max 8.58e-03 (limit 0.1).
  - Train step memory (**T2.6**): **pass** (output received 2026-12-29). 8 games × G 8 at the 30-turn cap: peak 19.41 GiB of 23.5,
    rollouts 93.2 s, update 95.5 s, 1,110 turns trained, first ratio 1.0000.
- Acceptance tests:
  - A4.1: pass. `runs/smoke_A41/`; repeated with the refined logging in `runs/smoke_A41b/`.
  - Resume on the workstation: `smoke_A41b` was resumed (3 `config.resume_*` files), and its metrics hold batches 1–25 once each.
  - A4.2: done, 90 of 90 batches. `runs/grpo_A/`.
  - A4.3: pass. `runs/grpo_A_test/`, against `runs/llm_baseline_v3/`.

## Numbers that matter

Level 1, test split, 100 games, 1 rollout each, 50-turn cap. Both runs were made on 2026-12-24 with the same settings:

| Metric | Untrained (v3) | **GRPO option A (`best`, batch 90)** |
|---|---|---|
| Win rate | 0.73 [0.64, 0.82] | **0.99 [0.97, 1.00]** |
| Mean normalised score | 0.745 [0.66, 0.83] | 0.99 [0.97, 1.00] |
| Mean turns on wins | 17.1 | 5.5 |
| No `COMMAND:` line | 5.9% | 0% |

- Paired over the same games: 27 were won only by the trained model, 1 only by the untrained one.
- v3 agrees with the Phase 3 reference (v2: 0.74 [0.65, 0.83]).
- The one loss (game 1200043) is a loop: mostly `open chest` / `close chest` until the 50-turn cap.

Training (`runs/grpo_A/metrics.jsonl`, means over 10 batches, 30-turn cap):

| Batches | Return | Win | No command | Off-list | Turns | Zero-variance groups | Token NLL |
|---|---|---|---|---|---|---|---|
| 1–10 | 0.462 | 0.590 | 7.9% | 28.3% | 20.8 | 0.00 | 1.20 |
| 11–20 | 0.725 | 0.796 | 7.1% | 21.8% | 16.2 | 0.00 | 1.16 |
| 21–30 | 0.809 | 0.858 | 4.9% | 14.7% | 13.6 | 0.00 | 1.07 |
| 31–40 | 0.888 | 0.910 | 2.9% | 10.8% | 10.5 | 0.04 | 0.82 |
| 41–50 | 0.906 | 0.920 | 1.7% | 7.2% | 9.4 | 0.18 | 0.73 |
| 51–60 | 0.970 | 0.975 | 0.5% | 3.2% | 6.9 | 0.48 | 0.26 |
| 61–70 | 0.966 | 0.968 | 0.4% | 1.4% | 7.3 | 0.50 | 0.18 |
| 71–80 | 0.997 | 0.998 | 0.1% | 0.4% | 5.7 | 0.83 | 0.14 |
| 81–90 | 0.986 | 0.987 | 0.1% | 0.5% | 5.7 | 0.82 | 0.10 |

- Val win rate (50 games): 0.74 at batch 5, 0.84 at 20, 0.92 at 40, 0.98 at 60, 1.00 at 90. Val was not measured before training.
- Update stability: first-update ratio 1.0000 on every batch; last-update clip fraction ≤ 0.031; approximate KL ≤ 0.0026.
- A4.1 (game 1000062): mean return 0.49 over batches 1–5, 0.82 over 16–20 (`smoke_A41`); 0.49 to 0.78 in the repeat, and 0.84 over 21–25.

## What was built
- `train/advantages.py`: `episode_advantages`
- `train/loss.py`: `clipped_surrogate`, `diagnostics`
- `rollout/batched.py`: lockstep batched rollouts, `play_groups`
- `train/grpo.py`: batching, scoring, update, `games_for_batch`, `train_step`, `evaluate`, `train`, and the log of penalised turns
- `train/checkpoint.py`: `load_adapter` (weights only, for evaluation)
- `envs/textworld_env.py`: interpreter commands (`save`, `restore`, `restart`, `quit`, `script`, `transcript`) no longer reach the game
- `utils/config.py`: `TrainConfig`, `load_train`; `configs/train_grpo.yaml`
- `scripts/train_grpo.py`; `scripts/run_eval.py --adapter`
- `tests/phase4_grpo/*`; new cases in `tests/phase0_env/test_env.py` and `tests/phase3_reward/test_checkpoint.py`
- `docs/phase4_remote_runbook.md`

## Deviations from BUILD_PLAN.md
- **Settings:** `grpo_A` used the `configs/train_grpo.yaml` defaults with no overrides. The smoke runs used 1 game, G 16,
  1 minibatch, 20 batches (`smoke_A41b` was extended to 25 on resume).
- **Game sampling differs from DECISIONS.md (2026-12-06).** The decision says games are drawn without replacement within each
  pass over the 199 train games. `games_for_batch` draws 16 games independently for each batch, without repeats only
  inside a batch. Over 1,440 draws, 198 of 199 games were played, each at most 13 times. Accepted as run by the human, 2026-12-29.
- **Batched rollouts** were added; the plan's `play_group` plays one episode at a time.

## Decisions made this phase
Understanding mode, updates per batch, std floor 0.1, and recomputed old log-probs. All in DECISIONS.md: yes.
The game-sampling deviation above was accepted and added on 2026-12-29.

## Known issues and risks
- **Level 1 is saturated (high, for Phase 5).** Final win rate cannot separate options A and C when A is already at 0.99.
  See "To settle before Phase 5".
- **Little spare GPU memory (medium).** T2.6 peaked at 19.4 of 23.5 GiB, and `runs_grpo_A.log` contains 153 failed-allocation warnings. The run recovered from all
  of them, but headroom on the 24 GiB card is small. Lower `gen_batch` or `micro_batch_tokens` if Phase 5 runs out.
- **Late updates rest on few groups (medium).** `update` averages the loss over the tokens of groups with non-zero advantages only,
  so dropping zero-variance groups does not shrink the step. With about 80% of groups dropped, 2–3 of 16 games drive each batch's
  updates; the mean gradient norm rose from 0.49 (batches 1–10) to 1.29 (81–90), with a peak of 7.3 at batch 77 (clipped to 1.0). Consider early stopping.
- **Little written reasoning remains (medium).** Test replies average about 7 words; the ones read simply state the command
  twice. Neither the reward nor the turn cap asks for reasoning. This may matter at higher levels, and it limits A5.3, which compares thinking text.
- **Recorded commit is wrong (low).** `runs/grpo_A/config.json` lists `b69315e`, but the run already used the logging
  committed 7 minutes after it started, in `3c228ee`: it ran from uncommitted changes. Use `3c228ee` as the closest
  commit, and commit before starting Phase 5 runs.
- **Starting adapter was not saved (low).** It should be reproducible from seed 0 (`train_grpo.py` seeds torch before
  `attach_lora`), but this was not checked. A5.1 needs the same one.
- **`action_logprobs` is an override** (MENTOR-WRITTEN): rewrite later.

## Compute used

| Item | GPU-h |
|---|---|
| Smoke runs (rollouts + updates) | 0.7 |
| A4.2, wall-clock including validation | 5.4 |
| A4.3 and the v3 baseline | 0.3 |
| **Total, without the GPU tests** | **6.4 of the 20 approved** |

- **A4.2 split:** rollouts 2.39 h (48%), updates 2.60 h (52%); the rest is mostly validation and checkpoints.
- **Throughput:** about 17 batches per hour over the run, against 5.5 estimated. Batches got much faster as episodes
  shortened: about 475 s each in batches 1–10, 50 s in batches 81–90.
- **Phase 5 estimate:** up to about 5.5 h for option C with the same settings, plus 0.1–0.3 h of evaluation. If C learns more slowly, episodes
  stay long and it costs more; 90 batches at the initial speed would be about 12 h.

## Where things live
- Run: `runs/grpo_A/{config.json, metrics.jsonl, invalid.jsonl, ckpt/, best/}`, log `runs_grpo_A.log`
- Best checkpoint: `runs/grpo_A/best/` (batch 90; also the final batch)
- Test: `runs/grpo_A_test/`, `runs/llm_baseline_v3/`; episodes in `data/trajectories/<run_id>/episodes.jsonl`
- Smoke: `runs/smoke_A41/`, `runs/smoke_A41b/`, log `runs_smoke_A41.log`
- **Replaying the training games:** `games_for_batch(train_games, 16, seed=0, batch)` for batches 1–90. Checked against
  `invalid.jsonl`: all 22,662 logged turns belong to the games it predicts.
- `runs/`, `data/` and the logs are gitignored: they are not in the repository, so keep a backup.

## Settled for Phase 5 (2026-12-29, DECISIONS.md)
- Option A already wins 0.99 on level 1, so A and C are compared on **level 2** (`configs/games/level_2.yaml`): 4 rooms, 6 objects,
  8 moves, 3 subquests, one point each. Fallback if the untrained model wins under about 5%: 3 rooms, 5 objects, 6 moves, 2 subquests.
- Train A, then C, from the same untrained adapter, on the same games for the same number of batches.
- One joint budget of 50 GPU-hours for Phases 5 and 6. Phase 6 has no level 3 or automatic progression.
- The Phase 5 estimate under "Compute used" assumed level 1. For level 2, expect about 7–14 h per training run, to be revised from the baseline.

## First three steps for the next phase
1. Commit, then on the workstation build the level-2 games and evaluate the untrained model on level-2 **val** games.
2. From that baseline, confirm the difficulty, turn cap, batch sizes and number of batches. Re-run the memory test if the cap goes up.
3. Build option C: `turn_advantages`, the `advantage_mode` switch, and tests T5.1–T5.7; then a one-game smoke test on level 1.
