# Learning log

One dated line per review or resolved stuck point: function, difficulty, resource that helped, highest hint rung reached.

| Date | Function | What was learned / what tripped | Resource | Rung |
|---|---|---|---|---|
| 2026-11-27 | seeds_for | Partially correct. Gap filled by mentor: unknown/wrong-case split must raise; overlap checked across all splits regardless of the one requested. | — | understanding mode |
| 2026-11-27 | build_game | Not explained (answer described TextWorldEnv instead). Gaps filled by mentor: seed passed to tw-make; fixed file name and returned path; failure detected by exit code → RuntimeError. Revisit. | TW-MAKE | understanding mode |
| 2026-11-27 | TextWorldEnv | Partially correct. Gaps filled: request all six infos (not only admissible commands); done on won/lost/limit; step-before-reset error; reset gives score 0 and restarts the step count. Score ≠ reward (reward is Phase 3). Asked how commands reach the game: in-process Frotz via Jericho, paused between steps. | — | understanding mode |
| 2026-11-27 | build_split | Partially correct: bulk build with skip was right. Gap filled: returns every path of the split (skipped ones too) in seed order. | — | understanding mode |
