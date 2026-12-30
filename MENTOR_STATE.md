# Mentor state

Mode: standard
Tests written by: mentor
Understanding-then-implement mode: Phase 0, Phase 1 (named by the human, 2026-11-27). Phase 2: NORMAL mode (human writes, hint ladder), 2026-11-28; switched to understanding mode for the rest of Phase 2 (LLMPolicy, transcript_logprobs, open load.py items), 2026-12-05. Phase 3: understanding mode (named 2026-12-06), no SFT warm-start. Phase 4: understanding mode (named 2026-12-07). Phase 5: understanding mode (named 2026-12-29). New format: phase overview first, then at most 2–3 conceptual questions on the main functions (no edge cases or code), then the mentor implements helpers included. Human explains → mentor grades correct / partially correct / incorrect with a hint → once correct, mentor implements (`# MENTOR-WRITTEN (understanding mode)`), runs tests, logs a one-liner in PROGRESSION.md.
Plan file: docs/BUILD_PLAN.md (kept in docs/ by choice, 2026-11-22)
Environment: conda env `fagent` (Python 3.11.18, TextWorld 1.7.0); the human manages it
Current phase: 5 — not scaffolded; waiting for the level-2 baseline and GPU tests (see "Level 2" below). Phase 4 closed 2026-12-29 (handoffs/phase_4.md; test win rate 0.99 vs 0.73 untrained; closing commit hash still to be filled in). Note: `pytest tests/phase4_grpo` without -m runs GPU tests on the laptop's 4 GB GPU: use -m 'not gpu'. Phase 3 closed 2026-12-06 (handoffs/phase_3.md; budget approved). Phase 2 closed 2026-12-06 (handoffs/phase_2.md). Phase 1 closed 2026-11-28 (handoffs/phase_1.md). Phase 0 closed 2026-11-27 (handoffs/phase_0.md; Kaggle T0.1 deferred, approved)

## Functions

- seeds_for — implemented (understanding mode), tests passing
- build_game — implemented (understanding mode), tests passing
- TextWorldEnv.__init__ — implemented (understanding mode), tests passing
- TextWorldEnv.reset — implemented (understanding mode), tests passing
- TextWorldEnv.step — implemented (understanding mode), tests passing
- TextWorldEnv.close — implemented (understanding mode)
- build_split — implemented (understanding mode), tests passing

## Level 2 (started 2026-12-29, at the human's request)

- Setting recorded in DECISIONS.md 2026-12-29: 4 rooms / 6 objects / length 8 / 3 subquests; fallback 3 / 5 / 6 / 2.
- Done by the mentor: `quest_breadth` in LevelConfig and build_game; build_split skips excluded seeds; configs/games/level_2.yaml;
  scripts/find_seeds.py (fills the seed ranges and exclude_seeds); tests/phase0_env/test_level2.py.
- Replaced 2026-12-30 (DECISIONS.md, docs/level_2_redesign.md): now 2 subquests, no point may depend on a door. 200 / 50 / 100 games, all
  walkthroughs win, max_score 2, 69 solution shapes. Old set (3 subquests, one shape) is in data/games_backup/level_2_breadth3.
- `l2_untrained_val` (win rate 0.02) belongs to the old games. On the workstation, move the old data/games/level_2 away before make_games.py.
- Next: level-2 GPU tests (test_gpu.py -k level2) and untrained baseline on level-2 VAL games (workstation), then confirm difficulty, turn cap and batch count.
- Plan for Phases 5 and 6 confirmed 2026-12-29 (DECISIONS.md): A then C on level 2, same untrained adapter, joint 50 h, no level 3 or progression.
- Option C (understanding mode; Q1-Q3 partial → explained, LEARNING_LOG 2026-12-29): returns_to_go, turn_advantages, `advantage_mode` switch
  implemented 2026-12-29; tests/phase5_turnlevel (18, T5.1-T5.7) passing. Not run on the real model yet.
- To approve: gamma 1.0, leave_one_out off, min_alive 4 (proposed defaults in configs/train_grpo.yaml). Next for C: one-game smoke test on level 1.

## Phase 4 functions (understanding mode)

- episode_advantages, clipped_surrogate, diagnostics — implemented 2026-12-22; tests passing (T4.1–T4.6)
- rollout/batched.py, train_step, train (train/grpo.py) — implemented 2026-12-22; tests passing (T4.7–T4.9)
- load_adapter, penalised_turns, is_blocked — added 2026-12-23/24; tests passing

## Phase 3 functions (understanding mode; no SFT)

- compute_reward / turn_is_invalid — implemented (Q1 correct); tests passing
- group_signal — implemented (helper, with Q1); tests passing
- runner reward wiring — done; tests passing
- clean_observation + runner cleaning + admissible_header — implemented (Q2 correct); tests passing; checked on all 2,516 baseline observations
- save_checkpoint / load_checkpoint — implemented (Q3 correct); T3.7 passing, mutation-checked (fails without RNG or optimiser restore)
Tests: tests/phase3_reward (34). Laptop data/games is STALE (pre-only_last_action): regenerate before local runs.
Acceptance done 2026-12-06: runs/llm_baseline_v2 = 0.74 [0.65, 0.83] (Phase 4 reference); signal check data/trajectories/variance_l1 (non-zero variance 1.0; mixed outcomes 0.62 at cap 50, 0.84 at cap 30).
Phase 4 decisions approved 2026-12-06 (DECISIONS.md): own loop, training cap 30 (eval 50), per-turn log-prob recompute, reward frozen, K = 16 × G = 8 (128 episodes per step). max_new_tokens 96 (training), gen batch 64, micro-batch ≤ 3.5k tokens. Budget approved 2026-12-06. Carry-overs to Phase 4: updates per batch (settle in the overview; human wants the GRPO mechanism discussed in detail), T2.6 (fast kernels installed and re-swept 2026-12-06: ~10–11 min per step, ~90 batches in 16 h). Handoff draft: handoffs/phase_3.md. T2.6 still open.

## Phase 2 functions (normal mode: human writes)

- load_model_and_tokenizer / attach_lora / trainable_report — human-written, open items finished in understanding mode; tests passing
- action_logprobs — override 2026-12-05; tests passing (T2.3)
- LLMPolicy.__init__ / encode_prompt / act — implemented (understanding mode); tests passing
- transcript_logprobs — implemented (understanding mode); tests passing (T2.4)
Tests: tests/phase2_model (tiny local Qwen2-style model, CPU) + gpu tests (T2.1 real model, T2.6). Fast suite 115/115 on 2026-12-05.
Gate status (2026-12-06): A2.1 + A2.2 in runs/llm_baseline (copied to laptop; A2.2 on 4090 only). A2.3 written by mentor at the human's request
(runs/llm_baseline/failure_taxonomy.md, awaiting human review). T2.6 skipped for now (laptop GPU 4 GB), must run before Phase 4.
Decision 2 recorded. LoRA targets decided (lm_head dropped), 2026-12-06. Handoff draft: handoffs/phase_2.md. Gate questions done (LEARNING_LOG).

## Open decisions due in Phase 2

- Decision 2: thinking mode vs output format (default: template thinking off, free thinking + COMMAND: line).
- LoRA targets (from scripts/print_modules.py), recorded in configs/model.yaml and DECISIONS.md.
- history_budget switches from words to tokens: re-tune configs/prompt.yaml.
- Observation clutter (banner, status line): clean or keep?
- Design issue for Phase 4: our prompts put the history inside one user message, so turn k+1's prompt is NOT
  turn k's prompt + action. The single-pass trick (T2.4 / TG §12) needs prefix-consistent prompts (a multi-turn
  chat transcript). transcript_logprobs is tested generically; using it in training needs a prompt-format
  decision before Phase 4.

## Phase 1 functions

- game_paths — implemented (understanding mode, gaps filled), tests passing
- parse_command — implemented (understanding mode, gaps filled), tests passing
- History.add / History.render — implemented (understanding mode), tests passing
- build_prompt — implemented (understanding mode), tests passing
- RandomPolicy (__init__, act) / WalkthroughPolicy.act — implemented (understanding mode, gaps filled), tests passing
- validate — implemented (understanding mode, gaps filled), tests passing
- write_episode / read_episodes — implemented (understanding mode, gaps filled), tests passing
- play_episode / play_group — implemented (understanding mode, gaps filled), tests passing
- summarise / bootstrap_ci — implemented (understanding mode, explanation skipped), tests passing
- Acceptance A1.1 — done 2026-11-27: win rate 0.27 [0.19, 0.36], runs/random_baseline/metrics.json

Tests: tests/phase1_loop (73 fast + T1.6 slow). Validated through the mentor's understanding-mode implementation (no separate reference).

## Phase 0 tests (validated against a throwaway reference, then deleted)

Fast (`pytest -m cpu`): T0.1, T0.2, T0.3, T0.4 (+ split edge cases), T0.5 (+ step-before-reset, missing file), T0.7, build_game failure, build_split skip, one-game walkthrough.
Slow (`pytest -m slow`): T0.6 (20 games, about 1 min).

## Open decisions due this phase

- None to approve. Handoff must record level-1 seed ranges in DECISIONS.md, the system packages needed, generation time per game, and `requirements.lock` from Kaggle.

## Notes for later phases

- At level 1, max_score is 1 for 93/100 test games and 2 for 7 (one intermediate point). Reward is mostly, not always, sparse. Relevant to the Phase 3 reward (sparse) and the Phase 3 zero-variance check.

## Overrides

- action_logprobs — 2026-12-05 (human's structure kept; fixed batch dim, no_grad, gather shape, device, float32 log-softmax). Rewrite later.

## Resource gaps

(none)
