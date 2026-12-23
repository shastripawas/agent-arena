# Handoff: Phase 3 -> Phase 4

Date: 2026-12-06 (written by the mentor; approved by the human 2026-12-06)
Commit hash: 610023c (closing commit)
Author: shastripawas (mentor-drafted)

## Status
- Unit tests: fast suite 149 passed, 4 deselected (`pytest -m "not gpu and not slow" -q`); `tests/phase3_reward/` 34 tests,
  including T3.1–T3.3 and T3.7 (mutation-checked: fails without the RNG or optimiser restore).
- Acceptance tests:
  - A3.1, A3.2: dropped (no SFT, decision 3).
  - Re-baseline with the Phase 3 prompt: `runs/llm_baseline_v2/` (RTX 4090).
  - Signal check: `data/trajectories/variance_l1/episodes.jsonl` (50 train games × G 8). `runs/variance_l1/signal.json`
    was not copied to the laptop; the numbers below were recomputed from the trajectories with `group_signal`.
  - T2.6 (GPU memory headroom for G): **carried over to Phase 4 step 1**. The memory sweep covers the same ground in part (generate batch 64 plus a forward/backward pass fit in 24 GiB).
  - Real checkpoint restore on Kaggle (BUILD_PLAN §6): not done; do it with the first Phase 4 smoke run.

## Numbers that matter

Level 1, test split, 100 games, 1 rollout each, 50-turn cap:

| Metric | LLM v1 (Phase 2 prompt) | **LLM v2 (Phase 3 prompt, reference)** |
|---|---|---|
| Win rate | 0.79 [0.71, 0.87] | **0.74 [0.65, 0.83]** |
| Mean normalised score | 0.80 [0.72, 0.875] | 0.755 [0.67, 0.84] |
| Mean turns on wins | 18.6 | 18.3 |
| No `COMMAND:` line | 8.7% | 5.5% |
| History truncated | 62% of turns | 7.3% of turns |
| Off-list commands (of parsed) | 23% | 37% |
| Repeats an already-failed command | 3.1% of parsed turns | 10.1% |
| s/turn (4090) | 0.252 | 0.288 |

- v1 vs v2 is not a real difference: over the same 100 games, 15 were won only by v1 and 10 only by v2 (exact McNemar p = 0.42).
- The prompt fixes did their job (truncation 62% → 7%, format errors down by a third). But with the full history in view,
  the model repeats its own failed commands more often. This is behaviour Phase 4 should train away; the off-list penalty gives it signal.
- Off-list rule check: of 927 penalised off-list turns in v2, 19 were short forms of a valid command (`take grape` for
  `take grape from counter`), and only 2 scored. The false-positive rate is low enough to keep the rule.

Signal check (50 train games × 8 rollouts, win rate 0.755, 27.0 turns per episode):

| Training turn cap | Mixed win/loss groups | All won | All lost | Turns per episode |
|---|---|---|---|---|
| 50 (as run) | 0.62 | 0.38 | 0.00 | 27.0 |
| 40 | 0.74 | 0.26 | 0.00 | 24.3 |
| **30 (decided)** | **0.84** | **0.16** | **0.00** | **20.6** |
| 25 | 0.84 | 0.14 | 0.02 | 18.4 |

- Every group has non-zero return variance at cap 50 (`frac_nonzero_variance` 1.0). In 38% of them it comes only from
  invalid penalties; the 30-turn training cap cuts that to 16%.
- Reference for Phase 4 at the 30-turn cap (recomputed from the v2 trajectories): test win rate 0.63.

## What was built
- `reward/reward.py`: `turn_is_invalid`, `compute_reward` (understanding mode)
- `agent/observation.py`: `clean_observation` (understanding mode)
- `eval/signal.py`: `group_signal` (understanding mode)
- `train/checkpoint.py`: `save_checkpoint`, `load_checkpoint` (understanding mode)
- `rollout/runner.py`: per-turn reward, cleaned prompt and history (records keep the raw text)
- `agent/prompt.py`: configurable `admissible_header`; `utils/config.py`: `RewardConfig`, `load_reward`, new prompt fields
- `configs/reward.yaml` (**frozen** for Phases 4 and 5), `configs/prompt.yaml` (cleaning on, `history_budget` 1500, placeholder examples)
- `scripts/measure_variance.py`; `scripts/run_eval.py` now records the reward
- `tests/phase3_reward/*`

## Deviations from BUILD_PLAN.md
- No SFT: `train/sft.py`, T3.4–T3.6, A3.1, A3.2 dropped (decision 3, human, 2026-12-06).
- Test folder is `tests/phase3_reward/`, not `tests/phase3_reward_sft/`.
- Prompt changed in Phase 3 and the LLM baseline re-run; v2 is the reference (human, 2026-12-06).
- Phase 4 training turn cap 30, not the plan's 2× shortest solution (8); evaluation stays at 50 (human, 2026-12-06).

## Decisions made this phase
Decisions 3 and 4, the prompt fixes, the reference run, decisions 5 and 6 (turn cap) and the per-turn log-prob method. All copied into DECISIONS.md: yes.

## Known issues and risks
- **T2.6 not run (high):** G = 8 is unverified for training memory (rollout + backward). Run it before A4.1.
- **Repeated failed commands (medium):** 10% of parsed turns in v2. Watch the invalid rate in the Phase 4 diagnostics.
- **Per-turn log-prob cost (medium):** one forward pass per turn, prompts up to about 1.5k history tokens. Batch turns; measure in A4.1.
- **Penalty-dominated groups (low at cap 30):** 16% of groups carry only penalty signal. Watch the zero-variance and penalty-only fractions.
- **`action_logprobs` is an override** (MENTOR-WRITTEN): rewrite later.
- Laptop `data/games` is stale (pre-`only_last_action`): regenerate before any local run.

## Compute used
About 0.8 GPU-hours on the 4090 (v2: 763 s for 2,651 turns; variance: 10,812 turns, about 52 min at 0.288 s/turn).
### Phase 4 budget: RTX 4090, measured with `scripts/memory_sweep.py` (2026-12-06; approved by the human 2026-12-06)

Sweep: real prompts from `variance_l1`, `max_new_tokens` 96, **no fast kernels** (`fla` and `causal_conv1d` not installed).
Weights + adapter: 3.57 GiB.

| Generate batch B | Peak GiB | s per call (96 decode steps) | s per turn |
|---|---|---|---|
| 16 | 6.82 | 5.31 | 0.332 |
| 32 | 10.02 | 5.97 | 0.187 |
| **64** | **16.86** | **10.02** | **0.157** |
| 96 / 128 / 160 | OOM (single 4.1 / 5.5 / 6.9 GB allocation during prefill) | | |

| Training micro-batch (no gradient checkpointing) | Peak GiB | Tokens/s (fwd + bwd + AdamW) |
|---|---|---|
| 1 sequence, 1,430 tokens | 9.11 | 2,398 |
| **3 sequences, 3,681 padded tokens** | **17.82** | **1,555** |
| ≥ 6,976 tokens | OOM | |

- Memory per generated sequence is about 0.21 GiB, and about 3.9 MB per training token. That is roughly twice the estimates: the PyTorch fallback for the linear-attention layers allocates large intermediates.
- Each training turn is 716 tokens on average (p95 1,305, max 1,737; tokenizer count on 1,500 variance-run turns).

**Settings (≥ 17 GiB in use in both halves of a step)**
- Rollouts: 128 episodes per step (K 16 × G 8), generated in **2 calls of 64** per round. Peak about 16.9 GiB.
- Training: micro-batches of **≤ 3.5k padded tokens** (about 4–5 turns, grouped by length to cut padding), gradients accumulated over the whole batch. Peak about 18 GiB. Gradient checkpointing is not needed: bigger micro-batches did not raise tokens/s.
- `max_new_tokens` 96 for training rollouts; evaluation keeps 256 (decided 2026-12-06).

**Time per step (K 16 × G 8, 30-turn cap)**

| Part | Amount | Time |
|---|---|---|
| Rollouts | ~2,670 turns; 30 rounds, batch shrinking as episodes finish (simulated from the variance run) | **~7.6 min** (0.17 s/turn) |
| Training | ~2,670 turns × 716 tokens ≈ 1.9M tokens at ~1,600–2,400 tokens/s | **~13–20 min** |
| **Step** | | **~21–28 min → ~2.5 steps per GPU-hour** |

Rollouts are now 1.7× faster than playing one episode at a time (0.288 s/turn). Training is ~70% of the step: recomputing the
716-token prompt for every turn dominates.

**Phase 4 within the 20 h plan cap**

| Item | GPU-h |
|---|---|
| Kernel install + re-sweep + T2.6 | 0.5 |
| A4.1 smoke (one game) | 1 |
| A4.2 training: ~16 h → ~40 rollout batches × 128 = ~5,100 episodes, ~640 game draws (~3.2 passes over 199 games, ~26 episodes per game) | 16 |
| Val evaluation every 5 batches (50 games, cap 50, ~4 min each) | 0.6 |
| A4.3 test evaluation (100 games, ~8 min) + slack | 1.9 |
| **Total** | **20** |

**Biggest lever: fast kernels.** Install `flash-linear-attention` and `causal-conv1d` on the workstation, then re-run the sweep.
They replace exactly the slow, memory-hungry fallback path. They should speed up training and generation, and may let a
generation batch of 128 fit. If training throughput doubles, the same 16 h gives about 70 batches (~5.6 passes).

**T4 note.** BUILD_PLAN §1 says to design for a 16 GB T4. B_gen, micro-batch tokens and K go in `configs/train_grpo.yaml`.
On a T4 (no bfloat16, ~13 GiB usable): B_gen about 32, micro-batch about 1.5k tokens. Measure with the sweep before use.

## Where things live
- Reference: `runs/llm_baseline_v2/{metrics,config}.json`, `data/trajectories/llm_baseline_v2/episodes.jsonl`
- Signal check: `data/trajectories/variance_l1/episodes.jsonl` (gitignored; `runs/variance_l1/signal.json` on the workstation only)
- Phase 2 reference: `runs/llm_baseline/`

## First three steps for the next phase
1. On the workstation: install `flash-linear-attention` and `causal-conv1d`, re-run `scripts/memory_sweep.py`, run T2.6; update the budget if the kernels change the numbers.
2. Scaffold Phase 4 (`train/advantages.py`, `train/loss.py`, `train/grpo.py`, `configs/train_grpo.yaml` with `max_turns: 30`); overview first.
3. A4.1 smoke run on one train game; confirm a real checkpoint restore on the target machine.

## Addendum (2026-12-06): re-sweep with fast kernels

`flash-linear-attention` and `causal-conv1d` were installed on the workstation and `scripts/memory_sweep.py` was re-run.
Peak memory did not change; speed did.

| Measure | Before kernels | After kernels |
|---|---|---|
| Generate, B 64 (s per call / s per turn) | 10.02 / 0.157 | 8.15 / 0.127 |
| Generate, B 32 | 5.97 / 0.187 | 4.22 / 0.132 |
| Training, 3 sequences (tokens/s) | 1,555 | **8,595** |
| Peak GiB (gen B 64 / train 3.7k tokens) | 16.86 / 17.82 | 16.86 / 17.82 |

- The OOM at B ≥ 96 is the MLP's intermediate tensor during prefill, B × prompt length × 24,576 bytes: exactly 5.52 GB at
  B 128 with 1,756-token prompts. The kernels do not touch it. A larger batch would not help anyway: s per turn is almost
  the same at B 32 and B 64. Generate batch stays at **64**.

**Updated time per step (K 16 × G 8, 30-turn cap)**

| Part | Time |
|---|---|
| Rollouts: ~2,670 turns, 2 calls of 64 per round (simulated) | ~6.0 min |
| Training: ~1.9M tokens at ~6.5–8.6k tokens/s | ~3.7–5 min |
| **Step** | **~10–11 min → ~5.5 steps per GPU-hour** |

Rollouts are now ~60% of the step.

**Updated Phase 4 plan within the approved 20 h:** 16 h of training ≈ **~90 rollout batches**, ~11,500 episodes, ~1,440 game
draws, about 7 passes over the 199 train games (~58 episodes per game). With this many passes, memorising the train games
is now the main risk. Watch val win rate every 5 batches and keep the best-on-val checkpoint. Stopping early once val
stops improving is allowed and saves budget for Phase 5. The memory settings are unchanged.
