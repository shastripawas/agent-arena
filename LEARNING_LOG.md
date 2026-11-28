# Learning log

One dated line per review or resolved stuck point: function, difficulty, resource that helped, highest hint rung reached.

| Date | Function | What was learned / what tripped | Resource | Rung |
|---|---|---|---|---|
| 2026-11-27 | seeds_for | Partially correct. Gap filled by mentor: unknown/wrong-case split must raise; overlap checked across all splits regardless of the one requested. | — | understanding mode |
| 2026-11-27 | build_game | Not explained (answer described TextWorldEnv instead). Gaps filled by mentor: seed passed to tw-make; fixed file name and returned path; failure detected by exit code → RuntimeError. Revisit. | TW-MAKE | understanding mode |
| 2026-11-27 | TextWorldEnv | Partially correct. Gaps filled: request all six infos (not only admissible commands); done on won/lost/limit; step-before-reset error; reset gives score 0 and restarts the step count. Score ≠ reward (reward is Phase 3). Asked how commands reach the game: in-process Frotz via Jericho, paused between steps. | — | understanding mode |
| 2026-11-27 | build_split | Partially correct: bulk build with skip was right. Gap filled: returns every path of the split (skipped ones too) in seed order. | — | understanding mode |
| 2026-11-27 | Phase 0 gate | (a) split overlap: correct; added memorisation of same games. (b) score vs reward: partial; missed that cumulative score as reward pays the same progress every later turn (1,1,2,2,3 → 9 vs 3). (c) seed 1000183: partial; game is winnable, walkthrough wording fails; parser ambiguity can waste turns that are not the agent's fault. | — | gate |
| 2026-11-27 | History, build_prompt | Correct. Added: truncated flag matters for the Phase 2 single-pass trick (T2.4); fixed-before-changing text order also helps caching. | — | understanding mode |
| 2026-11-27 | summarise, bootstrap_ci | Not explained (human skipped: "I got it"). Revisit: turn-weighted invalid rate; resampling with replacement. | STATS-BOOT | understanding mode |
| 2026-11-27 | parse_command | Partial; gaps filled: marker only at line start, case-insensitive marker, command case kept, stripped. | — | understanding mode |
| 2026-11-27 | Random/WalkthroughPolicy | Partial; gap filled: a valid off-plan command (e.g. "look") also wastes a turn; re-planning from info["policy_commands"] each step avoids index drift. | TW-GYM | understanding mode |
| 2026-11-27 | validate | Partial; gaps filled: missing/extra fields, unknown type, schema_version, list elements; isinstance(True, int) is True so bool must be excluded. Learned: `rollout` = index of the attempt within the group. | — | understanding mode |
| 2026-11-27 | write/read_episodes | Partial; gap filled: JSONL with turn lines then a summary line (turns not nested); reading groups by episode_id until the summary. | — | understanding mode |
| 2026-11-27 | play_episode/play_group | Partial; gaps filled: cap is max_turns (turns, not env steps); independence comes from env.reset() per rollout. Learned: turn ≠ step (invalid turn = no step). | GUIDE-PROJECT | understanding mode |
| 2026-11-27 | game_paths | Partial; gap filled: missing non-excluded file is an error (silent skips would change eval results); other splits never considered because seeds come from seeds_for. | — | understanding mode |
| 2026-11-28 | Phase 1 gate | (a) partial: the trained model's LOWER bound must exceed random's upper bound 0.36 (non-overlapping intervals), not its point estimate. (b) partial: main reason is that log-probs must condition on the exact input the model saw; any rebuild difference (config, budget, tokenizer, cleaning) scores a different input. (c) correct; added: silent changes give wrong numbers rather than crashes, hence schema_version. | — | gate |
