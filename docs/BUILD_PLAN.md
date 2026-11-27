# Foundation Agent: Project Layout and Build Plan

Version 0.2, updated 17 Nov 2026 (added section 9, the demo UI track). Scope: the first learning stage only (RL fine-tuning of the core model on TextWorld), plus a demo UI for it. Later mental states (memory, world model, learned reward) are outlined in section 8 and are not yet approved.

**Two tracks, two builders.** Phases 0 to 6 (section 4) are implemented by the human with a mentor agent. The demo UI (section 9) is built entirely by an agent, with no human coding.

**Read first**

| Document | What it gives you |
|---|---|
| [Project guide](https://claude.ai/artifact/4RgbMnhcyrYAGAJGd5uj3J) | Plain-language overview: environment, loop, recording, reward |
| [Technical guide](https://claude.ai/artifact/2ii4R8WH2M4PAyL4rzKbKU) | LoRA, policy gradient, GRPO, multi-turn options A/B/C, failure modes |
| [Architecture](https://claude.ai/artifact/LGAFzZv7f9PZb1i4aNpcpL) | Approved decisions, mental states, roadmap |
| [Demo UI prototype](https://claude.ai/artifact/4hLGzm6xfFzuZWGpdmNtsy) | Clickable design reference for section 9. Sample data only. |

Section numbers such as "TG §11" below refer to the technical guide.

---

## 1. Fixed decisions and constraints

| Item | Decision |
|---|---|
| Compute | Kaggle free GPU (about 30 GPU-h/week, 12 h sessions) for training; Colab free for debugging. Design for **one 16 GB T4 per process**. |
| Base model | Qwen3.5-2B with a LoRA adapter. Base weights frozen. |
| Environment | TextWorld, procedurally generated games. |
| Algorithm | Multi-turn GRPO. Built in two steps: episode-level (option A), then turn-level reward-to-go (option C). |
| Fallback (not approved) | Qwen3-4B as model; turn-level PPO with a value head as algorithm. |

**Known risk carried into this plan.** The multi-turn GRPO paper tested two-turn tasks only, and the practitioner's guide ran TextWorld with PPO. Multi-turn GRPO on TextWorld with a 2B model is therefore an untested combination. Phase 5 contains an explicit decision gate for this.

---

## 2. Repository layout

```
foundation-agent/
├── README.md                  # how to install, run tests, run each phase
├── BUILD_PLAN.md              # this file
├── DECISIONS.md               # dated log of every decision and who approved it
├── pyproject.toml             # package + pinned dependencies
├── requirements.lock          # exact versions that passed Phase 0 on Kaggle
│
├── configs/
│   ├── games/
│   │   ├── level_1.yaml       # world_size, nb_objects, quest_length, seed ranges
│   │   ├── level_2.yaml
│   │   └── level_3.yaml
│   ├── prompt.yaml            # system text, output format, history budget
│   ├── reward.yaml            # shaping constants
│   ├── model.yaml             # model id, quantisation, LoRA rank/alpha/targets
│   ├── sft.yaml
│   ├── train_grpo.yaml        # group size, clip, lr, gamma, advantage mode
│   └── eval.yaml
│
├── src/fagent/
│   ├── envs/
│   │   ├── generate.py        # wraps tw-make; builds games from a level config
│   │   ├── splits.py          # train / val / test seed ranges, no overlap
│   │   └── textworld_env.py   # thin wrapper: reset(), step(), typed StepResult
│   ├── agent/
│   │   ├── prompt.py          # build_prompt(goal, history, obs) -> messages
│   │   ├── parser.py          # parse_command(text) -> (command | None)
│   │   ├── history.py         # append-only history + token budget (phase-1 memory)
│   │   └── policies.py        # RandomPolicy, WalkthroughPolicy, LLMPolicy
│   ├── rollout/
│   │   ├── schema.py          # TurnRecord, EpisodeRecord (dataclasses + validation)
│   │   ├── runner.py          # play one episode / one group of G episodes
│   │   └── recorder.py        # JSONL writer and reader
│   ├── reward/
│   │   └── reward.py          # compute_reward(prev_score, score, max_score, valid)
│   ├── model/
│   │   ├── load.py            # load base model, attach LoRA, report trainable %
│   │   └── logprobs.py        # action_logprobs(model, prompt_ids, action_ids)
│   ├── train/
│   │   ├── advantages.py      # returns-to-go; episode-level and turn-level modes
│   │   ├── loss.py            # clipped surrogate, token mask
│   │   ├── grpo.py            # training loop: rollout -> loss -> step -> log
│   │   ├── sft.py             # warm-start on walkthroughs
│   │   └── checkpoint.py      # save / resume adapter, optimiser, step, RNG
│   ├── eval/
│   │   ├── evaluate.py        # run a policy on a fixed game set
│   │   ├── metrics.py         # win rate, score, turns, invalid rate, bootstrap CI
│   │   └── report.py          # before/after table as markdown
│   └── utils/
│       ├── seeding.py
│       └── logging.py         # metrics to CSV/JSONL (no paid tracker required)
│
├── scripts/
│   ├── make_games.py
│   ├── run_baseline.py
│   ├── run_sft.py
│   ├── run_grpo.py
│   └── run_eval.py
│
├── notebooks/
│   ├── colab_debug.ipynb      # clone repo, install, run fast tests
│   └── kaggle_train.ipynb     # clone repo, restore checkpoint, train, save
│
├── tests/
│   ├── phase0_env/
│   ├── phase1_loop/
│   ├── phase2_model/
│   ├── phase3_reward_sft/
│   ├── phase4_grpo/
│   ├── phase5_turnlevel/
│   └── conftest.py            # markers: cpu, gpu, slow
│
├── demo/                      # agent-built demo UI, see section 9
│   ├── server/                # FastAPI app; imports fagent, never re-implements it
│   ├── web/                   # static HTML, CSS, vanilla JS; no build step
│   ├── fixtures/              # sample episodes and metrics for mock mode
│   └── tests/
│
├── data/                      # git-ignored
│   ├── games/{level}/{split}/*.z8
│   └── trajectories/{run_id}/*.jsonl
├── runs/                      # git-ignored: checkpoints, metrics, reports
└── handoffs/
    ├── TEMPLATE.md
    └── phase_N.md             # one per completed phase
```

### Conventions

- **Everything is config-driven.** No constants in code for difficulty, reward, prompt or training settings.
- **Seeds define the splits.** Train, validation and test seed ranges never overlap. Test seeds are used only in `run_eval.py`.
- **Two kinds of test.** *Unit tests* run on CPU in under a minute and must pass on every commit (`pytest -m cpu`). *Acceptance tests* need a GPU and produce numbers; they are run once per phase and their outputs are saved under `runs/`.
- **Every training run is resumable.** A Kaggle session can end at any time.
- **Every run has a `run_id`** and writes its full config next to its outputs.

---

## 3. Phase overview

| Phase | Name | Main output | GPU needed | Planning budget* |
|---|---|---|---|---|
| 0 | Environment and scaffolding | Games generate and load on Kaggle and Colab | No | 0 h |
| 1 | Interaction loop and recorder | Random agent plays; valid trajectory files | No | 0 h |
| 2 | Model player and baseline | Untrained model's metrics on the test set | Yes | up to 4 h |
| 3 | Reward and SFT warm-start | Reward module; optional warm-started adapter | Yes | up to 4 h |
| 4 | GRPO, episode-level (option A) | First RL-trained adapter | Yes | up to 20 h |
| 5 | GRPO, turn-level (option C) | A/C comparison; algorithm decision | Yes | up to 20 h |
| 6 | Curriculum and final report | Trained adapter + phase-1 results report | Yes | up to 30 h |

\* Budgets are planning caps I estimated, not measurements. Phase 2 measures real throughput (seconds per turn) and every later budget must be recomputed from that number.

A phase is **done** when all its unit tests pass, its acceptance tests are run and recorded, and `handoffs/phase_N.md` is written.

---

## 4. Phases

### Phase 0: Environment and scaffolding

**Goal.** A repository that installs cleanly on both platforms and can generate, load and step TextWorld games deterministically.

**Build**

1. Package skeleton, `pyproject.toml`, test markers.
2. `envs/generate.py`: build a game from a level config via `tw-make custom --world-size --nb-objects --quest-length --seed --output`.
3. `envs/splits.py`: seed ranges per level and split.
4. `envs/textworld_env.py`: wrapper around `textworld.gym.register_game` / `make`, requesting `objective`, `admissible_commands`, `max_score`, `won`, `lost`, `policy_commands`.
5. `configs/games/level_1.yaml`: the easiest setting. Start from the simplest setting in the practitioner's guide (2 rooms, 3 objects, 4-step quest) or easier.
6. Both notebooks: clone, install, run `pytest -m cpu`.

**Passing tests** (`tests/phase0_env/`)

| ID | Test | Passes when |
|---|---|---|
| T0.1 | `test_install` | `import textworld, fagent` succeeds on Kaggle and on Colab |
| T0.2 | `test_generate_deterministic` | The same level config and seed produce games whose opening observation and walkthrough are identical across two builds |
| T0.3 | `test_seeds_differ` | Two different seeds produce different walkthroughs |
| T0.4 | `test_splits_disjoint` | Train, val and test seed sets have empty pairwise intersections for every level |
| T0.5 | `test_env_contract` | `reset()` returns text plus the requested info keys; `step(cmd)` returns observation, numeric score, boolean done, info |
| T0.6 | `test_walkthrough_wins` | Feeding `policy_commands` step by step ends with `won == True` and `score == max_score`, on 20 generated games |
| T0.7 | `test_step_limit` | An episode of "look" commands terminates at `max_episode_steps` |

**Handoff to Phase 1**

- Commit `requirements.lock` with the exact versions that passed on Kaggle.
- Record in the handoff: any system packages the install needed, and game generation time per game.
- Generate and store level-1 games: 200 train, 50 val, 100 test. Record the seed ranges in `DECISIONS.md`.
- If T0.6 fails for some games, record the failing seeds and exclude them; do not proceed with unwinnable games in any split.

---

### Phase 1: Interaction loop and recorder

**Goal.** The full loop from the project guide (prompt builder, policy, parser, environment, logger) working end to end with policies that need no GPU.

**Build**

1. `agent/prompt.py`: goal + history + newest observation. Output format: free thinking, then a final line `COMMAND: <text>`.
2. `agent/parser.py`: extract the command; return `None` if absent or malformed.
3. `agent/history.py`: append-only list with a token budget. Record whether truncation happened (it breaks the single-pass trick in TG §12).
4. `agent/policies.py`: `RandomPolicy` (uniform over admissible commands), `WalkthroughPolicy` (replays `policy_commands`).
5. `rollout/schema.py`, `recorder.py`: one JSON line per turn, one summary line per episode. Fields as in the project guide §7, plus `action_token_ids` and `old_logprobs` (empty for non-LLM policies).
6. `rollout/runner.py`: `play_episode(policy, game)` and `play_group(policy, game, G)`.
7. `eval/metrics.py`: win rate, mean normalised score, mean turns on wins, invalid-command rate, bootstrap 95% interval.

**Passing tests** (`tests/phase1_loop/`)

| ID | Test | Passes when |
|---|---|---|
| T1.1 | `test_parser_cases` | A table of at least 15 strings parses as expected: clean command, extra whitespace, wrong case of `COMMAND:`, two command lines (last wins), no command (`None`), empty command (`None`) |
| T1.2 | `test_prompt_contains` | The built prompt contains the goal, the latest observation, and prior commands in order |
| T1.3 | `test_history_budget` | With a small budget, the prompt stays under it and the `truncated` flag is set |
| T1.4 | `test_record_roundtrip` | An episode written by the recorder reads back equal to the in-memory records |
| T1.5 | `test_schema_validation` | A record missing a required field is rejected |
| T1.6 | `test_walkthrough_policy_wins` | `WalkthroughPolicy` wins 100% of 20 games through the full loop, so the loop itself loses no information |
| T1.7 | `test_invalid_counts_as_turn` | An unparseable output consumes a turn, is logged with `valid == false`, and the episode continues |
| T1.8 | `test_metrics_known_input` | Metrics on a hand-built set of five episode summaries equal hand-computed values |

**Acceptance**

- A1.1: Run `RandomPolicy` on the 100 level-1 test games. Save the metrics as `runs/random_baseline/metrics.json`. This is the floor every later number is compared with.

**Handoff to Phase 2**

- Record the random-policy metrics in the handoff.
- Record the decision on **admissible commands in the prompt** (shown or hidden at level 1). This is an open decision; get approval and log it in `DECISIONS.md`.
- Freeze the record schema. Any later change needs a version field bump and a migration note.

---

### Phase 2: Model player and baseline

**Goal.** Qwen3.5-2B plays through the same loop with a LoRA attached (untrained), and we have its baseline numbers and its real speed.

**Build**

1. `model/load.py`: load the model (try 16-bit first; 4-bit if memory requires), attach LoRA, print trainable parameter count and percentage. **Print the model's module names and choose LoRA targets from that list** (the architecture is not a plain transformer; do not copy target names from tutorials).
2. `agent/policies.py`: `LLMPolicy` with sampling (temperature 1.0 for rollouts), a cap on new tokens per turn, and capture of generated token ids and their log-probabilities.
3. `model/logprobs.py`: `action_logprobs(model, prompt_ids, action_ids)` using teacher forcing.
4. `scripts/run_baseline.py`.
5. Decide how the model's built-in thinking mode maps onto our output format, and record it.

**Passing tests** (`tests/phase2_model/`)

| ID | Test | Passes when |
|---|---|---|
| T2.1 | `test_base_frozen` | Every base parameter has `requires_grad == False`; trainable share is below 2% |
| T2.2 | `test_adapter_is_identity_at_init` | With the fresh adapter, logits on a fixed prompt equal the base model's logits within tolerance |
| T2.3 | `test_logprob_consistency` | Log-probabilities captured at generation equal those recomputed by `action_logprobs` within 1e-3 per token |
| T2.4 | `test_single_pass_equals_per_turn` | For an untruncated episode, one forward pass over the full transcript gives the same per-turn action log-probabilities as separate per-turn passes |
| T2.5 | `test_generation_cap` | No turn exceeds the configured new-token cap |
| T2.6 | `test_memory_headroom` (gpu) | A group of G rollouts at level 1 followed by one backward pass on that group completes on a T4 without out-of-memory, for the configured G |

T2.1 to T2.5 should also run on CPU against a tiny random model so they stay in the fast suite.

**Acceptance**

- A2.1: Untrained model on the 100 level-1 test games. Save `runs/llm_baseline/metrics.json` and all trajectories.
- A2.2: Throughput: seconds per turn and turns per GPU-hour. Save to the same folder.
- A2.3: Read 20 trajectories and write a short failure taxonomy (for example: format errors, loops, wrong object, gives up).

**Handoff to Phase 3**

- Report baseline metrics next to the random floor.
- **Recompute every later budget** from A2.2 and update the table in section 3.
- **Decision gate, model:** if T2.6 cannot pass at any G ≥ 4, or tooling for Qwen3.5 blocks progress, request approval to switch to the fallback model and log it.
- Pass on the failure taxonomy: it decides the reward constants and prompt changes in Phase 3.

---

### Phase 3: Reward and SFT warm-start

**Goal.** A tested reward function, and a decision (with evidence) on whether to warm-start with SFT.

**Build**

1. `reward/reward.py`: `r_t = (score_t − score_{t−1}) / max_score − c · [invalid]`, constants from `configs/reward.yaml`.
2. Wire reward into the runner so each `TurnRecord` carries it.
3. `train/sft.py`: build demonstrations from walkthroughs on **train seeds only**; loss on the command line only, thinking left free (default; alternative is an open decision in TG §14).
4. `train/checkpoint.py`: save and resume adapter, optimiser state, step counter, RNG state.

**Passing tests** (`tests/phase3_reward_sft/`)

| ID | Test | Passes when |
|---|---|---|
| T3.1 | `test_reward_example_game` | The five-turn example (score 1, 1, 2, 2, 3 of 3) yields rewards 1/3, 0, 1/3, 0, 1/3 and return 1.0 |
| T3.2 | `test_reward_invalid_penalty` | An invalid turn yields exactly `−c` |
| T3.3 | `test_return_bounds` | For any valid winning episode, return equals 1.0; for any episode, return ≤ 1.0 |
| T3.4 | `test_sft_uses_train_seeds_only` | No demonstration comes from a val or test seed |
| T3.5 | `test_sft_mask` | Loss is computed only on target-command tokens; changing prompt tokens' labels does not change the loss |
| T3.6 | `test_sft_overfits_one_example` | On a single demonstration, loss falls below a small threshold within a fixed number of steps (tiny model on CPU) |
| T3.7 | `test_checkpoint_resume` | Train k steps, save, reload, train k more: parameters equal those from 2k uninterrupted steps (same seeds) |

**Acceptance**

- A3.1: SFT on a small demonstration set (start near 60, the size the practitioner's guide reported as effective), then evaluate on the level-1 test set. Save as `runs/sft_warmstart/`.
- A3.2: Check that thinking text is still produced after SFT (mean thinking length before vs after).

**Handoff to Phase 4**

- State which starting point Phase 4 uses: base adapter or SFT adapter. Default rule: use the SFT adapter if it beats the baseline win rate with non-overlapping 95% intervals **and** A3.2 shows reasoning is intact. Otherwise start from base and note why.
- Report the fraction of level-1 train games where a group of G baseline rollouts has **non-zero reward variance**. If that fraction is low, GRPO will have little signal: lower the difficulty or use the SFT start before beginning Phase 4.
- Freeze `configs/reward.yaml` for Phases 4 and 5 so their comparison is fair.

---

### Phase 4: GRPO, episode-level (option A)

**Goal.** A correct, resumable RL training loop using the simplest advantage: one group-normalised return per episode applied to all its generated tokens.

**Build**

1. `train/advantages.py`: `episode_advantages(returns)` with a floor on the standard deviation; zero-variance groups return all zeros.
2. `train/loss.py`: clipped surrogate over generated tokens only, averaged over all tokens in the batch (TG §12).
3. `train/grpo.py`: loop of (a) sample games, (b) `play_group` with gradients off, (c) free generation cache, (d) compute loss and step, (e) log diagnostics, (f) checkpoint.
4. Diagnostics from TG §16: mean return, zero-variance fraction, clip fraction, approximate KL, token entropy, invalid rate, mean length.
5. Periodic evaluation on **val** games.

**Passing tests** (`tests/phase4_grpo/`)

| ID | Test | Passes when |
|---|---|---|
| T4.1 | `test_advantage_worked_example` | Returns [1.0, 0.6, 0.2, 0.0] give advantages ≈ [1.43, 0.39, −0.65, −1.17] |
| T4.2 | `test_zero_variance_group` | Equal returns give all-zero advantages, with no NaN or inf |
| T4.3 | `test_advantages_detached` | Advantages carry no gradient |
| T4.4 | `test_loss_matches_reinforce_at_ratio_one` | When current and old log-probs are equal, the loss gradient equals the gradient of `−mean(A · logp)` |
| T4.5 | `test_clip_behaviour` | With a positive advantage and ratio above 1+ε, the gradient through that token is zero; with a negative advantage and ratio above 1+ε it is non-zero |
| T4.6 | `test_token_mask` | Prompt and observation tokens contribute zero gradient |
| T4.7 | `test_only_lora_updates` | After one optimiser step, base weights are bit-identical and adapter weights changed |
| T4.8 | `test_bandit_learns` (cpu, tiny model) | On a synthetic one-turn task with two possible outputs and a fixed reward for one, the probability of the rewarded output rises above 0.9 |
| T4.9 | `test_resume_mid_run` | Kill and resume a run; the step counter, metrics file and checkpoint continue without duplication |

**Acceptance**

- A4.1 (smoke, gpu): train on **one** level-1 game for a short run. Mean return on that game rises clearly above its starting value. This proves the pipeline learns before real compute is spent.
- A4.2: full level-1 training within budget. Save metrics curves and checkpoints under `runs/grpo_A/`.
- A4.3: evaluate the best-on-val checkpoint on the level-1 **test** set.

**Exit criteria**

- Pass: test win rate above the Phase-4 starting point with non-overlapping 95% bootstrap intervals, and win rate (not only return) improved.
- If not passed within budget: go through TG §13 in order (zero-variance fraction, entropy, clip fraction, reward hacking), record what was found, and still hand off. Phase 5 can proceed because it changes the advantage only.

**Handoff to Phase 5**

- Hand over: `runs/grpo_A/` (config, curves, best checkpoint, test metrics), and the exact training-game sequence or sampling seed so Phase 5 can replay the same games.
- Report wall-clock split between rollouts and gradient steps.
- List any deviation from `configs/train_grpo.yaml` defaults and why.

---

### Phase 5: GRPO, turn-level (option C) and the algorithm decision

**Goal.** Add per-turn reward-to-go advantages and compare with option A under identical conditions. Decide which algorithm carries into the curriculum.

**Build**

1. `train/advantages.py`: `turn_advantages(group, gamma, mode)` computing reward-to-go per turn, normalised across rollouts still running at each turn index. Options: leave-one-out baseline; minimum number of live rollouts below which the episode-level advantage is used instead.
2. Config switch `advantage_mode: episode | turn`.
3. `eval/report.py`: side-by-side table and learning curves for A vs C.

**Passing tests** (`tests/phase5_turnlevel/`)

| ID | Test | Passes when |
|---|---|---|
| T5.1 | `test_reward_to_go` | For rewards [1/3, 0, 1/3, 0, 1/3] and γ = 1, returns-to-go are [1, 2/3, 2/3, 1/3, 1/3] |
| T5.2 | `test_discount` | With γ = 0.5 and rewards [0, 0, 1], returns-to-go are [0.25, 0.5, 1.0] |
| T5.3 | `test_two_turn_structure` | With two turns and γ = 1, the first-turn advantage depends on both rewards and the second-turn advantage only on the second reward |
| T5.4 | `test_ragged_groups` | Episodes of different lengths produce finite advantages; a turn index with one live rollout uses the fallback |
| T5.5 | `test_leave_one_out` | With leave-one-out on, a rollout's baseline is the mean of the others' values |
| T5.6 | `test_mode_switch_equivalence` | For one-turn episodes, `turn` and `episode` modes give identical advantages |
| T5.7 | all Phase-4 tests | Still pass with `advantage_mode: turn` where applicable (T4.3 to T4.9) |

**Acceptance**

- A5.1: train option C from the **same starting adapter, same games, same budget, same reward config** as A4.2. Save under `runs/grpo_C/`.
- A5.2: comparison report: test win rate with intervals, return curves against rollouts consumed, zero-variance fraction, invalid rate.
- A5.3: read 20 trajectories from each and note qualitative differences in the thinking text.

**Decision gate, algorithm** (log the outcome in `DECISIONS.md`, needs approval)

| Outcome | Action |
|---|---|
| C clearly better than A | Carry C into Phase 6 |
| A and C within noise | Carry A (simpler, stock tooling) |
| Neither beats its starting point | Stop. Propose the fallback: turn-level PPO with a value head on the frozen base. This becomes a new Phase 5b with its own tests before any curriculum work. |

**Handoff to Phase 6**

- The chosen `advantage_mode` and the frozen training config.
- The comparison report.
- Updated compute budget for Phase 6 from measured throughput.

---

### Phase 6: Curriculum and phase-1 final report

**Goal.** Scale the chosen method up the difficulty levels and produce the results that close the first learning stage.

**Build**

1. `configs/games/level_2.yaml`, `level_3.yaml`: raise one difficulty dimension at a time (rooms, objects, quest length).
2. Curriculum rule in `train/grpo.py`: advance when val win rate at the current level passes a set threshold; keep a share of earlier-level games in each batch.
3. Final evaluation script over all levels and all policies (random, base, SFT, RL).
4. `runs/final/REPORT.md` generated by `eval/report.py`.

**Passing tests**

| ID | Test | Passes when |
|---|---|---|
| T6.1 | `test_level_configs_ordered` | Each level is at least as hard as the previous on every dimension and harder on at least one |
| T6.2 | `test_curriculum_advance` | With mocked val metrics, the level advances exactly when the threshold is crossed |
| T6.3 | `test_replay_share` | Batches after an advance contain the configured share of earlier-level games |
| T6.4 | `test_no_test_leak` | No test seed of any level appears in any training or SFT trajectory file (checked over the whole `data/trajectories/` tree) |
| T6.5 | `test_report_reproducible` | Regenerating the report from saved metrics gives identical numbers |

**Acceptance**

- A6.1: final table: win rate, mean score, turns to win, invalid rate, for each policy at each level, with 95% intervals, on test games only.
- A6.2: transfer check: the level-1-trained adapter evaluated on level 2 before any level-2 training.
- A6.3: no regression: final adapter's level-1 test win rate is not below the Phase 5 result beyond noise.
- A6.4: 20 before-and-after trajectory pairs on the same test games, saved for reading.

**Handoff to the next stage (memory, world model)**

- Final adapter, merged and unmerged, with its config.
- `REPORT.md` and the full metrics.
- A list of failure cases the final agent still shows, grouped by cause. Failures caused by forgetting earlier observations are the motivation and test set for the memory stage.
- The frozen record schema and environment wrapper, which later stages must keep using so results stay comparable.

---

## 5. Handoff template

Every phase ends by filling `handoffs/phase_N.md`. A future agent or person should be able to continue from this file alone.

```markdown
# Handoff: Phase N -> Phase N+1

Date:
Commit hash:
Author:

## Status
- Unit tests: <passed/total>, command used:
- Acceptance tests: <ID: result, path to output> for each

## Numbers that matter
<metrics table with intervals; path to raw files>

## What was built
<files added or changed, one line each>

## Deviations from BUILD_PLAN.md
<what, why, who approved>

## Decisions made this phase
<copied into DECISIONS.md? yes/no>

## Known issues and risks
<each with severity and suggested fix>

## Compute used
<GPU-hours this phase; measured throughput; updated budget for next phase>

## Where things live
<checkpoints, trajectories, reports: exact paths or dataset names>

## First three steps for the next phase
1.
2.
3.
```

---

## 6. Working on free compute

- **Code lives in a git repository.** Notebooks only clone it, install it and call scripts. No logic in notebook cells.
- **Persist outside the session.** At every checkpoint, copy the adapter, optimiser state and metrics to storage that survives the session (for example a private Hugging Face repo or a Kaggle dataset). Confirm the chosen method works in Phase 3 (T3.7 plus one real restore on Kaggle).
- **Checkpoint on a timer**, not only on step count, so a 12-hour cut-off loses little.
- **Colab is for the CPU test suite and short GPU smoke tests.** Anything longer than about an hour goes to Kaggle.
- **Track GPU-hours per phase** in the handoff, against the weekly quota.

---

## 7. Open decisions (need approval before the phase that uses them)

| # | Decision | Needed by | Default if not discussed |
|---|---|---|---|
| 1 | Show admissible commands in the prompt? | Phase 1 handoff | Show at level 1, remove at higher levels |
| 2 | How the model's thinking mode maps to our output format | Phase 2 | Free thinking, then `COMMAND:` line |
| 3 | SFT warm-start: commands only, or with written reasoning? | Phase 3 | Commands only, thinking unsupervised |
| 4 | Invalid-output penalty `c` and any step cost | Phase 3 | `c = 0.02`, no step cost |
| 5 | Tooling: stock GRPO trainer vs our own loop | Phase 4 | Own loop for the loss (needed for option C), library for model loading and LoRA |
| 6 | Group size G and turns cap | Phase 4 | Largest G that passes T2.6; cap at twice the shortest solution length |
| 7 | Fallback model / PPO fallback | Gates in Phases 2 and 5 | Only on a failed gate, with approval |

---

## 8. After this plan (outline only, not approved)

| Stage | Adds | Depends on |
|---|---|---|
| Memory | A store recalled across episodes; tests built from Phase 6 "forgetting" failures | Frozen schema and wrapper from this plan |
| World model | Next-observation prediction from recorded trajectories; planning before acting | The trajectory corpus this plan produces |
| Reward and goals | Learned reward model; self-set sub-goals | Both of the above |
| New environment | A harder or more applied domain | A stable agent on TextWorld |

Each of these should get its own build plan in this same format once this one is complete.

---

## 9. Demo UI track (built by an agent, no human coding)

Working name: **Agent Arena**. Design reference: the [clickable prototype](https://claude.ai/artifact/4hLGzm6xfFzuZWGpdmNtsy). The prototype fixes layout, vocabulary and interaction; its data is fake.

### 9.1 Who it is for and what it must do

| Viewer | Has | Needs to leave with |
|---|---|---|
| Someone seeing the project for the first time (supervisor, interviewer, peer) | About three minutes, no setup | What the project is, proof it worked, a memory of watching the agent think |
| The builder, experimenting | A loaded model | A fast way to try games, seeds and checkpoints and read reasoning |

The interface answers five questions in this order. Each is one view.

| # | Question | View | Core content |
|---|---|---|---|
| 1 | What is this? | **Overview** | One-sentence claim, three-step "how it works", headline before/after tiles, two calls to action |
| 2 | Did it work? | **Results** | Before/after tiles with intervals; win rate by level for random, untrained, trained; training curve; how it was measured |
| 3 | Show me | **Play** | One game as a turn timeline: reasoning streamed live, the command sent, the game's reply, reward per turn. Status rail: score, turn, total reward, invalid outputs, valid commands |
| 4 | Is the difference real? | **Compare** | Same game and seed, untrained and trained side by side, stepped together |
| 5 | Let me dig | **Replay** | Table of recorded evaluation games with filters; open any one as a timeline. Needs no GPU |

**Experiment controls (Play and Compare):** agent or checkpoint, difficulty level, game seed (or random), show or hide valid commands, sampling temperature, next turn, auto-play, new game, and **take over** (the viewer types the next command).

### 9.2 Design rules

1. **Reasoning is the hero.** In Play, the model's thinking text is the largest thing on screen and streams token by token. Everything else supports reading it.
2. **Same component everywhere.** Play, Compare and Replay all render the one turn-timeline component. A turn always reads top to bottom: reasoning, command, game reply, reward.
3. **Every number shows where it came from.** Hovering or focusing a metric reveals its source file, number of games and split. No number is typed into HTML or JS; all come from the API.
4. **Never show sample data as real.** When the server runs on fixtures, a persistent banner says so on every view.
5. **Two modes, shown plainly.** A badge states `Live` (a model is loaded) or `Replay only`. In replay-only mode the Play and Compare controls that need a model are disabled with a one-line reason; Replay, Results and Overview work fully.
6. **States are designed, not left to chance.** Loading model, generating, invalid output, game won, turn limit reached, server error, empty table. Each has specified text.
7. **Plain words.** "Untrained" and "Trained", not "base" and "LoRA". "Valid commands", not "admissible". Technical names appear only as secondary labels.
8. **Works offline and prints nothing to a third party.** No CDN, no analytics, no remote fonts at runtime (bundle fonts or use system fonts).
9. **Accessible.** Keyboard reachable, visible focus, colour never the only signal (won/lost also in text), respects reduced motion (streaming becomes instant), light and dark themes.

### 9.3 Stack

| Layer | Choice | Not allowed |
|---|---|---|
| Server | FastAPI + Uvicorn. Pydantic models for every response. | Databases, task queues, template engines |
| Front end | Static `index.html`, one CSS file, vanilla JS modules. Charts drawn as inline SVG by a small `charts.js`. | Node, npm, bundlers, React/Vue, CSS frameworks, chart libraries |
| Streaming | `POST` returning newline-delimited JSON, read with `fetch` and a stream reader | WebSockets |
| State | In-memory session dict with a time limit; evaluation data read from `runs/` and `data/trajectories/` | Server-side persistence |
| Run | `python -m demo` (one command), flags `--mock`, `--replay-only`, `--host`, `--port` | Docker as a requirement |

Runtime dependencies added by the UI: `fastapi`, `uvicorn`. Nothing else.

### 9.4 Layout

```
demo/
├── __main__.py              # argument parsing, starts uvicorn
├── README.md                # how to run in each mode; how to deploy
├── server/
│   ├── app.py               # app factory, static mount, error handlers
│   ├── schemas.py           # pydantic response and request models
│   ├── data.py              # reads metrics, curves, trajectories from runs/ and data/
│   ├── sessions.py          # live game sessions, expiry, generation lock
│   ├── engine.py            # one turn: build prompt -> generate (streamed) -> parse -> env.step -> reward
│   ├── mock.py              # same interface as engine.py, driven by fixtures
│   └── routes.py
├── web/
│   ├── index.html
│   ├── css/app.css
│   └── js/
│       ├── api.js           # all fetch calls and the stream reader
│       ├── router.js        # hash routing between the five views
│       ├── timeline.js      # the turn-timeline component
│       ├── charts.js        # bars with intervals, line with area
│       └── views/{overview,results,play,compare,replay}.js
├── fixtures/                # sample episodes, metrics, curves (marked "sample": true)
└── tests/
    ├── test_api_contract.py
    ├── test_data.py
    ├── test_sessions.py
    ├── test_engine_parity.py
    ├── test_static.py
    └── test_browser_smoke.py   # Playwright, dev-only, marker `ui`
```

**Single source of truth.** `engine.py` must call `fagent.agent.prompt.build_prompt`, `fagent.agent.parser.parse_command`, `fagent.envs.textworld_env.TextWorldEnv` and `fagent.reward.reward.compute_reward`. It may not contain its own prompt text, parsing or reward arithmetic. If the UI and the training code ever disagree about a turn, the demo is lying.

### 9.5 API contract

| Method and path | Purpose | Returns |
|---|---|---|
| `GET /api/health` | Mode and options | `{mode: "live"\|"replay"\|"mock", sample: bool, agents: [...], levels: [...], max_turns}` |
| `GET /api/summary` | Overview content | Headline before/after metrics with intervals and sources |
| `GET /api/results` | Results view | Per level, per agent: win rate, score, turns to win, invalid rate, each with interval, n and source path |
| `GET /api/training/{run_id}` | Training curve | Steps and mean return; run config summary |
| `GET /api/episodes?agent=&level=&outcome=&limit=&offset=` | Replay table | Paged episode summaries |
| `GET /api/episodes/{id}` | One recorded game | Full turn list in the timeline's shape |
| `POST /api/games` | Start a live game | `{session_id, objective, observation, max_score, valid_commands}` |
| `POST /api/games/{sid}/turn` | Agent plays one turn | NDJSON stream of events (below) |
| `POST /api/games/{sid}/human` | Viewer plays one turn | One `turn` object |
| `DELETE /api/games/{sid}` | End a session | 204 |

Stream events, one JSON object per line, in this order: `{"type":"thinking","text":"<delta>"}` (many), `{"type":"command","text":"...","valid":true}`, `{"type":"observation","text":"...","score":n,"valid_commands":[...]}`, `{"type":"reward","value":x}`, `{"type":"done","outcome":"won"|"lost"|"limit"|null}`. On failure: `{"type":"error","message":"..."}` and the stream ends.

A **turn object** (used by Replay, the human endpoint and the end of a stream) has: `index, reasoning, command, valid, observation, score, max_score, reward, outcome`.

**Limits and safety.** Binds to `127.0.0.1` unless `--host` is given. One generation at a time (lock); a second request gets HTTP 429 with a clear message. Sessions expire after 30 minutes idle; at most 20 exist. Typed commands are capped at 200 characters and go only to the game. No endpoint accepts a file path. Compare is two sessions with the same level and seed, stepped one after the other by the client.

### 9.6 Where each view's data comes from

| View | Source | Available after |
|---|---|---|
| Overview, Results | `runs/*/metrics.json` written by `fagent.eval` | Core Phase 2 (baseline only), Phase 6 (complete) |
| Training curve | `runs/<run_id>/` metrics log | Core Phase 4 |
| Replay | `data/trajectories/**.jsonl` in the frozen record schema | Core Phase 1 |
| Play, Compare (live) | `fagent` loaded in-process with a chosen adapter | Core Phase 2 (untrained), Phase 4 (trained) |
| Any view, mock mode | `demo/fixtures/` | Immediately |

Because of mock mode, the UI track can start as soon as core Phase 1 freezes the record schema, and run in parallel with the human's work.

### 9.7 Rules for the building agent

- You write everything under `demo/`. You do not create or edit anything under `src/fagent/`. If `fagent` lacks something the UI needs, stop and record the request in the UI handoff; do not work around it by re-implementing logic.
- Build against `mock.py` and fixtures first. Switch to real data only through `data.py` and `engine.py`.
- Follow the prototype for layout, labels and interaction. Where this section and the prototype disagree, this section wins.
- Every phase ends with its tests green and a handoff file `handoffs/ui_N.md` (template in section 5).
- No human checks your work between phases, so do not mark a phase done on a judgement call. If a test cannot be run in your environment (for example Playwright cannot install a browser), say so in the handoff, mark the test skipped with the reason, and do not claim the behaviour is verified.
- Before the final handoff, take one screenshot of each view in light and dark theme and at 400 px width, and look at each for clipped text, overlap or unreadable contrast.

### 9.8 UI phases

| Phase | Name | Depends on core phase | Output |
|---|---|---|---|
| U0 | Contract and mock server | 1 (schema frozen) | API serving fixtures; contract tests |
| U1 | Shell, timeline, Replay | U0 | Navigable app; recorded games readable |
| U2 | Overview and Results | U1 | Tiles and charts from the API |
| U3 | Live Play | U2, core 2 | Streaming turns, take over, all states |
| U4 | Compare and polish | U3 | Side-by-side view; accessibility and responsive pass |
| U5 | Real data and packaging | U4, core 6 | One-command demo on final results; deployment notes |

#### U0: Contract and mock server

**Build:** `schemas.py`, `mock.py`, `routes.py`, `app.py`, `__main__.py`, fixtures (at least 6 episodes covering won, lost, limit, and one invalid turn; metrics for 3 agents × 3 levels; one curve). Every fixture file carries `"sample": true`.

| ID | Test | Passes when |
|---|---|---|
| TU0.1 | `test_health_modes` | `--mock` reports `mode: "mock", sample: true`; `--replay-only` reports `replay` |
| TU0.2 | `test_contract_shapes` | Every `GET` endpoint's response validates against its pydantic model |
| TU0.3 | `test_episode_matches_record_schema` | A fixture episode converts from the frozen `fagent` record schema without loss of any timeline field |
| TU0.4 | `test_stream_event_order` | The mock turn stream emits thinking, command, observation, reward, done in that order, each line valid JSON |
| TU0.5 | `test_errors` | Unknown session gives 404 with a message; over-long command gives 422 |
| TU0.6 | `test_one_command_start` | `python -m demo --mock` starts and `/api/health` answers within 10 seconds |

**Handoff to U1:** the OpenAPI document saved to `demo/openapi.json`; list of fixture ids; any field the record schema lacked.

#### U1: Shell, timeline, Replay

**Build:** `index.html`, `app.css`, `router.js`, `api.js`, `timeline.js`, `views/replay.js`; the mode badge and sample-data banner.

| ID | Test | Passes when |
|---|---|---|
| TU1.1 | `test_static_served` | `/` returns HTML; every script and stylesheet it references returns 200 from the same origin |
| TU1.2 | `test_no_external_requests` | No `http://` or `https://` URL to another host appears in any file under `web/` |
| TU1.3 | `test_no_literal_metrics` | No file under `web/` contains a hard-coded percentage or score used as content (scan for digit-percent patterns outside CSS) |
| TU1.4 | `test_replay_renders` (ui) | In a headless browser: the Replay table lists all fixture episodes; filtering by outcome changes the row count; opening an episode shows as many turn cards as the episode has turns |
| TU1.5 | `test_invalid_turn_visible` (ui) | The fixture's invalid turn shows the text "no command" and a negative reward chip |
| TU1.6 | `test_sample_banner` (ui) | The banner is visible on every view in mock mode |

**Handoff to U2:** screenshot of Replay; the timeline component's public functions.

#### U2: Overview and Results

**Build:** `charts.js`, `views/overview.js`, `views/results.js`, source tooltips.

| ID | Test | Passes when |
|---|---|---|
| TU2.1 | `test_tiles_match_api` (ui) | Each tile's before and after text equals the formatted values from `/api/summary` |
| TU2.2 | `test_bars_match_api` (ui) | The chart has one bar per agent per level; each bar's value label equals the API value |
| TU2.3 | `test_intervals_drawn` (ui) | Each bar has an interval mark whose pixel length is proportional to the API interval |
| TU2.4 | `test_source_shown` (ui) | Focusing a tile reveals its source path and n |
| TU2.5 | `test_missing_data_state` (ui) | With a fixture set lacking the trained agent, Results shows "No trained results yet" instead of an empty or zero bar |

**Handoff to U3:** screenshots of both views in both themes.

#### U3: Live Play

**Build:** `sessions.py`, `engine.py` (generation in a worker thread with a token streamer), `views/play.js`, all controls, take over, the status rail.

| ID | Test | Passes when |
|---|---|---|
| TU3.1 | `test_engine_uses_fagent` | `engine.py` imports the four `fagent` functions named in 9.4; a source scan finds no prompt text, no "COMMAND:" literal and no reward arithmetic in `demo/server/` |
| TU3.2 | `test_engine_parity` | On a tiny CPU model with a fixed seed, a turn produced through the engine equals the turn produced by `fagent.rollout.runner` for the same game: same command, observation, score and reward |
| TU3.3 | `test_stream_concatenates` | The concatenated `thinking` deltas plus the command equal the full generated text |
| TU3.4 | `test_generation_lock` | A second turn request during generation returns 429 |
| TU3.5 | `test_session_expiry` | An idle session is removed after the time limit; a request to it returns 404 |
| TU3.6 | `test_human_turn` | A typed valid command advances the game and returns a turn object; an invalid one returns the game's own reply and no score change |
| TU3.7 | `test_play_flow` (ui, mock) | New game → Next turn shows streaming text, then a command, reply and reward; the score meter and turn counter update; at game end both turn buttons are disabled and an outcome banner is shown |
| TU3.8 | `test_replay_only_disables_live` (ui) | In replay-only mode the live controls are disabled and the reason text is present |
| TU3.9 | `test_reduced_motion` (ui) | With reduced motion set, reasoning appears complete, not animated |

**Acceptance (needs a GPU session, run by the agent):** AU3.1: with the real model, play three full games through the HTTP API and save the three transcripts under `runs/ui_acceptance/`. Record time to first token and seconds per turn.

**Handoff to U4:** the acceptance transcripts and timings; any generation setting that had to differ from `LLMPolicy` and why.

#### U4: Compare and polish

**Build:** `views/compare.js`; responsive layout; keyboard pass; error and empty states; theme check.

| ID | Test | Passes when |
|---|---|---|
| TU4.1 | `test_compare_same_game` (ui, mock) | Both columns show the same goal and opening observation; "Next turn" advances both; each column's score chip updates independently |
| TU4.2 | `test_compare_uneven_length` (ui) | When one game ends first, its column shows the outcome and the other keeps stepping |
| TU4.3 | `test_keyboard_only` (ui) | Every control on every view is reachable and operable with Tab, Enter and Space; focus is visible |
| TU4.4 | `test_narrow_viewport` (ui) | At 400 px wide no element overflows the viewport horizontally except tables and charts inside their own scroll containers |
| TU4.5 | `test_contrast` | Each text/background token pair in `app.css`, in both themes, meets a 4.5:1 contrast ratio (computed from the CSS variables) |
| TU4.6 | `test_server_error_state` (ui) | When the API returns 500, the view shows the designed error message and a retry control |

**Handoff to U5:** screenshot set (5 views × 2 themes × 2 widths) and a list of anything that looked wrong but was left.

#### U5: Real data and packaging

**Build:** wire `data.py` to the final `runs/` and trajectory files; `--replay-only` bundle; `demo/README.md` with three recipes.

| Recipe | For | Notes |
|---|---|---|
| Laptop, replay only | Showing results anywhere | No GPU, no model download; needs only the `runs/` and trajectory files |
| Kaggle or Colab, live | A live demo on free compute | Start the server in the notebook and open it through the platform's port preview or a tunnel; the session is temporary |
| Cluster or workstation, live | Best experience | Bind to localhost and use SSH port forwarding |

| ID | Test | Passes when |
|---|---|---|
| TU5.1 | `test_real_metrics_roundtrip` | Every number served by `/api/results` equals the value in the `runs/` file it cites |
| TU5.2 | `test_no_sample_flag_on_real` | With real data, `sample` is false and the banner is absent |
| TU5.3 | `test_test_split_only` | Every episode served by Replay and every metric in Results comes from test seeds |
| TU5.4 | `test_replay_bundle_standalone` | The replay-only bundle starts in a clean environment with only `fastapi` and `uvicorn` installed (no `torch`, no `textworld`) |
| TU5.5 | all earlier `ui` tests | Pass against real data in replay-only mode |

**Final handoff:** `demo/README.md`, the bundle, final screenshots, known limitations.

### 9.9 UI open decisions

| # | Decision | Default |
|---|---|---|
| U-1 | Product name shown in the UI | "Agent Arena" |
| U-2 | Show sampling temperature as a control, or hide it under "Advanced"? | Under "Advanced" |
| U-3 | Allow untrained-vs-any-checkpoint in Compare, or only untrained vs final? | Any two agents |
| U-4 | Public hosting of the replay-only bundle | Not hosted; run locally |
| U-5 | Playwright as a dev-only test dependency | Allowed; tests marked `ui` and skippable |
