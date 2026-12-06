# Decisions

Dated log of every decision and who approved it. Open decisions are listed in docs/BUILD_PLAN.md §7.

| Date | Decision | Approved by | Notes |
|---|---|---|---|
| 2026-11-22 | BUILD_PLAN.md stays at `docs/BUILD_PLAN.md`, not the repo root | human | Deviation from the layout in BUILD_PLAN.md §2 |
| 2026-11-22 | Level 1 = 2 rooms, 3 objects, quest length 4, max 50 steps (proposed in `configs/games/level_1.yaml`) | human (2026-11-27) | Simplest setting from the practitioner's guide; confirm at the Phase 0 handoff |
| 2026-11-27 | Level-1 seed ranges: train 1000000–1000199 (200), val 1100000–1100049 (50), test 1200000–1200099 (100) | human (2026-11-27) | From `configs/games/level_1.yaml`; all 350 games generated |
| 2026-11-27 | Exclude train seed 1000183 via `exclude_seeds` in the level config. Its walkthrough fails ("locker" / "type X locker" name clash); the game itself is winnable with other wording | human (2026-11-27) | Walkthrough is the reference for WalkthroughPolicy (T1.6) and SFT demos; 199 usable train games |
| 2026-11-27 | T0.1 on Kaggle/Colab deferred; `requirements.lock` taken from the local `fagent` env (Python 3.11.18), to be re-checked on Kaggle before the first Kaggle run | human (2026-11-27) | Speed-up while the RTX 4090 workstation is available (3 days from 2026-11-27) |
| 2026-11-28 | Open decision 1: show admissible ("valid") commands in the prompt at level 1 (`show_admissible: true`); revisit at higher levels | human | Plan default |
| 2026-11-28 | Record schema frozen at SCHEMA_VERSION 1 (`src/fagent/rollout/schema.py`); `reward` field present as null until Phase 3. Any change needs a version bump and a migration note | human | Phase 1 handoff rule |
| 2026-11-28 | Phase 2 in normal mode (human writes function bodies; mentor scaffolds, coaches, reviews) | human | |
| 2026-12-05 | Rest of Phase 2 in understanding mode (human explains, mentor grades, then implements) | human | Applies to LLMPolicy, transcript_logprobs and the open load.py items |
| 2026-12-05 | Level 1 goal text names only the last quest action (`only_last_action: true`, tw-make `--only-last-action`). Games regenerated; random and LLM baselines re-run. Old full-goal LLM run kept as `llm_baseline_fullgoal` | human | Full goal spelled out the walkthrough: untrained Qwen3.5-2B won 0.95 [0.90, 0.99] vs random 0.27, leaving no headroom for training. Same worlds and walkthroughs; only the objective changes. Result: LLM 0.79 [0.71, 0.87], random 0.27 [0.19, 0.36] (unchanged) |
| 2026-12-06 | Open decision 2: chat-template thinking mode off (`enable_thinking: false` in `configs/model.yaml`); the model reasons freely in its reply and ends with a `COMMAND:` line | human | Plan default |
| 2026-12-06 | LoRA targets: every attention and MLP linear layer found by `scripts/print_modules.py` (`q/k/v/o_proj`, `in_proj_qkv/z/a/b`, `out_proj`, `gate/up/down_proj`); `lm_head` dropped | human | `lm_head` is tied to the input embeddings (`tie_word_embeddings=True`). Merging an adapter on it would also change the input side, and the layer adapters already cover the policy |
| 2026-12-06 | Phase 3 in understanding mode (phase overview first; at most 2–3 conceptual questions on the main functions; mentor implements after grading) | human | |
| 2026-12-06 | Open decision 3: no SFT warm-start. Phase 4 starts from the base model. `train/sft.py`, T3.4–T3.6, A3.1 and A3.2 are dropped from Phase 3 | human | The base model already wins 0.79; SFT would raise the share of all-win groups (zero GRPO signal) and narrow exploration. Revisit only if the non-zero-variance fraction turns out too low |
| 2026-12-06 | Open decision 4: invalid penalty `c = 0.02`, no step cost. A turn is invalid if the reply has no `COMMAND:` line **or** its command is not in the game's valid-command list | human | Phase 2 findings: 8.7% of turns unparseable, 23% of parsed commands off-list |
| 2026-12-06 | Phase 3 prompt fixes: clean observations (banner, status line), raise `history_budget`, placeholder example commands, "copy commands from the valid list"; re-run the LLM baseline as the new reference | human | Phase 2 findings, Finding 1 (62% of turns with truncated history) and Finding 3 |
