# Handoff: Phase 2 -> Phase 3

Date: 2026-12-06 (draft by the mentor; judgement fields marked HUMAN)
Commit hash: <to fill after commit>
Author: <human>

## Status
- Unit tests: fast suite 115/115 (`pytest -m cpu -q`), including T2.1–T2.5 on the tiny CPU model.
  GPU tests **not run**: T2.1 on the real model and T2.6 memory headroom. The laptop GPU (RTX 3050, 4 GB) cannot hold the bf16 model.
- Acceptance tests:
  - A2.1: done (RTX 4090 workstation, 2026-12-05). `runs/llm_baseline/{metrics,config}.json`, trajectories `data/trajectories/llm_baseline/episodes.jsonl`.
  - A2.2: done, on the 4090 only: 0.252 s/turn, 14,300 turns per GPU-hour (`runs/llm_baseline/metrics.json`). **Not measured on a T4.**
  - A2.3: done (mentor-written at the human's request, 2026-12-06; HUMAN: review): `runs/llm_baseline/failure_taxonomy.md` (table), detailed write-up in `notebooks/phase2_failure_findings.md` (committed).
  - T2.6: **open**. Must run on the workstation or a T4 before Phase 4 (it sets G, decision 6, and the model gate).

## Numbers that matter

Level 1, test split, 100 games, 1 rollout each, 50-turn cap, valid commands shown, goal names only the last action:

| Metric | Random | Untrained Qwen3.5-2B + fresh LoRA |
|---|---|---|
| Win rate | 0.27 [0.19, 0.36] | **0.79 [0.71, 0.87]** |
| Mean normalised score | 0.30 [0.215, 0.39] | 0.80 [0.72, 0.875] |
| Mean turns on wins | 31.1 | 18.6 |
| Invalid-output rate | 0.00 | 0.087 |

- All 21 LLM losses hit the 50-turn cap; none ended in a lost state.
- Earlier run with the full step-by-step goal: 0.95 [0.90, 0.99] (`llm_baseline_fullgoal`), which left no headroom. That is why `only_last_action` was adopted.
- Room above the baseline: 0.79 → walkthrough's 1.0. A win-rate interval that clears 0.87 needs roughly ≥ 0.93.

## What was built
- `model/load.py`: `load_model_and_tokenizer`, `attach_lora`, `trainable_report` (human-written; open items finished in understanding mode)
- `model/logprobs.py`: `action_logprobs` (override, rewrite later), `transcript_logprobs` (understanding mode)
- `agent/llm_policy.py`: `LLMPolicy` (`__init__`, `encode_prompt`, `act`) (understanding mode)
- `configs/model.yaml` (LoRA r 16, alpha 32, dropout 0, targets from `scripts/print_modules.py`); `scripts/print_modules.py`
- `LevelConfig.only_last_action` + `build_game --only-last-action`; level-1 games regenerated
- `scripts/run_eval.py --policy llm` (history measured in tokens); `notebooks/phase2_baseline_analysis.ipynb`
- `tests/phase2_model/*`

## Deviations from BUILD_PLAN.md
- Level-1 goal text shortened (`only_last_action: true`) because the full goal gave 0.95 untrained. Approved by the human 2026-12-05.
- Phase run in normal mode, then understanding mode from 2026-12-05 (human).
- Throughput measured on an RTX 4090, not a T4.

## Decisions made this phase
- Open decision 2: chat-template thinking off; free reasoning, then a `COMMAND:` line. Approved 2026-12-06.
- `only_last_action` goal at level 1. Approved 2026-12-05.
- LoRA targets: all attention and MLP linear layers; `lm_head` dropped (tied to the input embeddings). Approved 2026-12-06.
- Note: the A2.1 baseline ran with an adapter that also had `lm_head`. It was untrained (B = 0), so the numbers are unaffected.
Copied into DECISIONS.md? yes

## Known issues and risks
- **History cut short (high, Phase 3):** 62% of turns have `history_truncated`, from turn 4 on. The 400-token budget is eaten by the ASCII banner and the padded status line. This is probably the main cause of loops and undone progress. Fix: clean observations and raise `history_budget`.
- **Format errors (medium):** 8.7% of turns. 83% of these are a bare command with no `COMMAND:` prefix.
- **Off-list commands (medium):** 23% of parsed commands are not in the valid list. Some copy the system prompt's example commands.
- **T2.6 not run (high for Phase 4):** G = 8 is unverified on a T4. Model-switch gate pending.
- **`action_logprobs` is an override** (MENTOR-WRITTEN); rewrite it later.
- **Multi-turn prompt format (Phase 4):** prompts are not prefix-consistent, so `transcript_logprobs` cannot be used for training yet.

## Compute used
About 0.2 GPU-hours on the 4090 (A2.1: 633 s for 2,516 turns, plus the full-goal run and setup).
Budget recompute: provisional, 4090 numbers. HUMAN: approve before the section 3 table is changed.
- 14,300 turns per GPU-hour, batch size 1, rollouts only.
- One Phase 4 step with 4 games × G 8 × about 25 turns = 800 turns, so about 3.5 min of rollouts per step plus backward: roughly 15 steps per GPU-hour.
- A T4 is likely 4–8× slower (no bf16, lower throughput). Measure it with T2.6 before fixing the Phase 4–6 budgets.

## Where things live
- LLM baseline: `runs/llm_baseline/{metrics,config,failure_taxonomy}` + `data/trajectories/llm_baseline/episodes.jsonl` (gitignored; copies exist on the workstation and the laptop)
- Random baseline: `runs/random_baseline/`
- Games: `data/games/level_1/{train,val,test}/`

## First three steps for the next phase
1. Prompt fixes from the taxonomy (clean observations, raise the history budget, placeholder examples, "copy from the valid list"), then re-run the LLM baseline as the new reference.
2. Settle decisions 3 (SFT: commands only?) and 4 (invalid penalty `c`; whether off-list commands count as invalid), then scaffold `reward/reward.py`.
3. Run T2.6 on the workstation (or a T4) to fix G and the T4 throughput.
