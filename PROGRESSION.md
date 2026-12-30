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

## Phase 1: loop and recorder (understanding-then-implement mode)

- `agent.history.History`: append-only list of (command, observation) for one episode; `add()` records a turn, `render(budget, count_tokens)` returns the newest whole turns that fit plus a `truncated` flag. Import it in the runner to give the prompt its memory.
- `agent.history.count_words`: Phase 1 size measure (words); swapped for a tokenizer count in Phase 2.
- `agent.prompt.build_prompt`: turns goal + history + newest observation (+ valid commands if `show_admissible`) into [system, user] chat messages, text from `configs/prompt.yaml`. Import it wherever a policy needs its input (runner, demo engine).
- `eval.metrics.summarise`: win rate, mean normalised score, mean turns on wins, turn-weighted invalid rate from episode summaries. Import for every results table.
- `eval.metrics.bootstrap_ci`: percentile bootstrap interval of a mean (seeded, own RNG). Import to put 95% intervals on any metric.
- `agent.parser.parse_command`: pulls the command from the last line starting with `COMMAND:` (any case, at line start); None if absent/empty. Import wherever model text must become a game command (runner, demo).
- `agent.policies.PolicyOutput` / `Policy`: the policy interface (`reset()`, `act(messages, step) -> PolicyOutput(text, token_ids, logprobs)`). Subclass it for new policies (LLMPolicy in Phase 2).
- `agent.policies.RandomPolicy`: seeded uniform choice over the valid commands; the random floor.
- `agent.policies.WalkthroughPolicy`: plays the first command of TextWorld's plan from the current state; the "perfect play" check.
- `rollout.schema.TurnRecord` / `EpisodeRecord` / `validate` / `SchemaError` / `SCHEMA_VERSION`: the frozen record format and its checker. Import to build or inspect recordings.
- `rollout.recorder.write_episode` / `read_episodes`: append an episode to a JSONL file (turn lines + summary line) and read them back, validated. Import to save or load any trajectories.
- `rollout.runner.RolloutConfig` / `play_episode` / `play_group` / `episode_id`: the game loop; one episode, or G rollouts of one game. Import for evaluation, baselines and (Phase 4) training rollouts.
- `envs.games.game_paths`: (seed, path) of every playable game in a split, excluded seeds removed, missing files an error. Import whenever you need "the games of this split".
- `scripts/run_eval.py`: CLI that plays a policy on a split, writes `data/trajectories/<run_id>/episodes.jsonl` and `runs/<run_id>/{metrics,config}.json` with 95% intervals.
- `agent.llm_policy.LLMPolicy.__init__` / `encode_prompt`: keeps model, tokenizer and ModelConfig (seeded); turns chat messages into the exact prompt ids via the chat template with the assistant marker appended. Import `encode_prompt` wherever a recorded turn's prompt must be rebuilt for scoring (T2.3, Phase 4).
- `agent.llm_policy.LLMPolicy.act`: samples one reply (temperature/top_p from ModelConfig, top-k off, token cap) with gradients off; returns PolicyOutput(text, token_ids, logprobs) where logprobs come from the raw logits and match `model.logprobs.action_logprobs` (T2.3). Use it as the policy in `play_episode` / `play_group`.
- `model.logprobs.transcript_logprobs`: one forward pass over a whole transcript, per-span action log-probs equal to `action_logprobs` per turn (T2.4); invalid spans raise ValueError. Phase 4 training speed-up, usable only with prefix-consistent prompts (open decision).
- `model.load.load_model_and_tokenizer` / `attach_lora` / `trainable_report`: frozen base on ONE device ("auto" = CUDA else CPU), configured dtype (clear error for bf16 on a T4), optional 4-bit NF4; LoRA adapter (model returned in eval mode); parameter counts via numel. Import these first in any script that needs the model.
- `LevelConfig.only_last_action` (+ `build_game` passes `--only-last-action`): level option for a goal that names only the final action; on at level 1 since 2026-12-05.
- `reward.reward.compute_reward` / `turn_is_invalid`: per-turn reward = score gain / max_score − c on an invalid turn (no COMMAND: line, or a command outside that turn's admissible list); constants in `configs/reward.yaml`, frozen after Phase 3. Used by the runner; Phase 4 sums them into returns.
- `eval.signal.group_signal`: per-game share of rollout groups with differing returns (GRPO signal), all-won / all-lost / penalty-only shares. Import in `scripts/measure_variance.py` and Phase 4 diagnostics.
- `rollout.runner.RolloutConfig.reward`: pass a RewardConfig to get `reward` on every TurnRecord and `total_reward` on the episode; None keeps Phase 1/2 behaviour.
- `agent.observation.clean_observation`: strips the ASCII banner and the padded status line (kept as `(You are in: Room)`), collapses blank lines; idempotent. The runner applies it to prompt + history when `prompt.clean_observations` is on; records keep the raw text (source of truth if the cleaner changes).
- `PromptConfig.admissible_header`: heading of the valid-commands section ("copy one exactly" since Phase 3).
- `train.checkpoint.save_checkpoint` / `load_checkpoint`: adapter tensors only + optimiser state (Adam moments, per-param step) + step + `extra` + full RNG states (Python, NumPy, torch CPU/CUDA); written to a temp dir and swapped in, so a crash never leaves a half checkpoint. Resume = identical to uninterrupted training (T3.7). Import in the Phase 4 training loop.
- `train.advantages.episode_advantages`: one group's returns → (R − mean) / max(population std, floor), float32, detached; equal returns (or G = 1) give exact zeros. Floor 0.1 (DECISIONS.md 2026-12-22). T4.1–T4.3. Call once per game group, never across the batch.
- `train.loss.clipped_surrogate` / `diagnostics`: PPO clipped objective on masked (generated) tokens, negated; old log-probs and advantages are constants; pass `n_tokens` = whole-batch generated-token count so micro-batch losses sum to the token-level batch average. Diagnostics: clip_frac, approx_kl ((r−1)−log r), ratio mean/max (≈ 1 on a batch's first update, else check T2.3). T4.4–T4.6; mutation-checked (sign, min→max, old not detached, sample std all fail).
- `utils.config.TrainConfig` / `load_train` + `configs/train_grpo.yaml`: K 16, G 8, cap 30, 96 tokens, gen batch 64, micro-batch 3.5k tokens, 2 minibatches × 1 epoch (A4.1 overrides to 1), clip 0.2, floor 0.1, lr 1e-5 (check in A4.1).
- `rollout.batched.play_groups` / `sample_replies` / `EpisodeState`: all K×G episodes advance in lockstep; each round's replies are generated in left-padded batches of `gen_batch` (sorted by prompt length). Records are identical to `play_episode`'s (tested field for field). Replies carry no sampling log-probs (`old_logprobs` empty): keeping raw logits for 64 × 96 steps would cost ~6 GB.
- `train.grpo`: `episodes_to_items` (advantage per group → one item per turn, zero-advantage groups dropped), `pack_micro_batches` (length-sorted, ≤ micro_batch_tokens padded), `score_items` (one left-padded pass, `logits_to_keep`, equals `action_logprobs`), `update` (minibatches of whole groups, interleaved; θ_old log-probs from the first minibatch's own pass and a no-grad pre-pass for the rest, packed identically; grad-norm clip), `games_for_batch` (pure function of seed and batch: replayable for Phase 5), `train_step`, `evaluate`, `train` (metrics.jsonl, ckpt/ + best/, resume truncates metrics to the checkpoint). T4.7–T4.9 passing; T4.9 compares a killed+resumed run with an uninterrupted one (mutation: no truncation → fails).
- `scripts/train_grpo.py`: builds the setup and calls `train`; `--set key=value` overrides, `--game-seed` for the A4.1 one-game run; seeds torch before `attach_lora` so fresh runs repeat; re-running resumes.
- `train.advantages.returns_to_go` / `turn_advantages` (Phase 5, option C): per-turn reward still to come, normalised among the group's rollouts still running at that turn (same std and floor as option A); fewer than `min_alive` running → that rollout's episode advantage; optional leave-one-out baseline. T5.1–T5.6.
- `TrainConfig.advantage_mode` (`episode` default / `turn`), `gamma`, `leave_one_out`, `min_alive`; used only in `episodes_to_items`, so rollouts, loss and update are shared by both options. T5.7 (kill + resume in turn mode).
