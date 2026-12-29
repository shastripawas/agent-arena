# Agent Arena demo: deployment notes

As of 2026-12-24. This document covers how to put the demo online or run it locally, what needs a server or a GPU, and the
smallest change that makes it work on GitHub Pages. It adds to `docs/BUILD_PLAN.md` section 9, which stays the source of
truth for the pages, API, tests and build phases U0–U5.

**Building the API and static export was approved on 2026-12-24; publishing was not.** Proposals that need a decision are listed at the end.

## Summary

- **No GPU is needed** for Overview, Results, the training curve or Replay. They only show saved results.
- **A GPU server is needed** only when the model plays new games (live Play and Compare).
- **GitHub Pages cannot run the API**, because it only serves files. It can serve the same pages if the API's answers are saved
  as JSON files in advance.
- **Real level-1 results can be used now.** Level 2 results can be added later by running the export again.

## Current state

| Piece | State |
|---|---|
| `docs/Agent Arena demo prototype.html` | Design prototype. All data is made up and typed into the page. Shows a "sample data" banner. |
| `index.html` (repository root, also on GitHub `main`) | Same page with the banner **commented out** (line 128). |
| API and static export, `demo/` folder | Code written 2026-12-24 (`demo/README.md`, `handoffs/ui_0.md`). The export works on the real level-1 results. The HTTP endpoints are untested until `fastapi` is installed. |
| Web pages (U1, U2) and live play (U3, U4) | Not built. |
| Real data | Level-1 metrics and recorded test games for random, untrained and trained; the training curve in `runs/grpo_A/metrics.jsonl`. |

The prototype settles layout, wording and interaction. It makes no API calls.

## What each page needs

| Page or feature | Data | Server | GPU | GitHub Pages |
|---|---|---|---|---|
| Overview, Results | `runs/<run_id>/metrics.json` | no, if exported | no | yes |
| Training curve | `runs/<run_id>/metrics.jsonl` | no, if exported | no | yes |
| Replay | `data/trajectories/<run_id>/episodes.jsonl` | no, if exported | no | yes |
| Side-by-side replay of recorded games | same | no, if exported | no | yes |
| Play and Compare with scripted sample games | typed into the page | no | no | yes, only if labelled as sample |
| Take over (viewer types commands) | a running TextWorld game | **yes** | no | no |
| Play and Compare with the model | model, adapter, game files | **yes** | **yes** | no |

## Deployment options

| | A. GitHub Pages | B. Replay server | C. Live server |
|---|---|---|---|
| Works | Overview, Results, Replay | same as A | everything |
| Runs | nothing: files only | FastAPI, `--replay-only` | FastAPI with the model loaded |
| Software | none on the host | Python, `fastapi`, `uvicorn` | B plus PyTorch, Transformers, PEFT, TextWorld |
| GPU | no | no | yes, about 8 GB or more (estimate) |
| Where | GitHub | laptop or a basic CPU host | the RTX 4090 workstation, or a temporary Kaggle or Colab session |
| Good for | a public link | showing results from a laptop | a live demonstration |

### Live server details

- **Laptop GPU (RTX 3050, 4 GB): too small.** Weights plus adapter take 3.57 GiB before any generation.
- **Speed on the RTX 4090:** about 0.3 s per turn (level-1 evaluation, one game at a time).
- **CPU only:** may work but would be slow. Not measured.
- **Downloads:** base model about 5 GB; `runs/grpo_A/best/adapter.pt` 65 MB; level-1 game files 146 MB.
- **One generation at a time.** A second request gets HTTP 429 (plan 9.5). This suits a presentation, not many visitors.
- **Access:** keep the server on `127.0.0.1` and forward the port, rather than opening it to the internet:

  ```bash
  ssh -L 8000:127.0.0.1:8000 <user>@<workstation>    # then open http://127.0.0.1:8000 on the laptop
  ```

  Use whichever port the server is started with.

## GitHub Pages: minimal changes

Build the app as planned, then add one export step. The pages stay the same in every deployment.

1. **Export script** (built: `demo/export_static.py`). Calls the same code as the API's `GET` routes and saves each response:

   | API route | Exported file |
   |---|---|
   | `GET /api/health` | `api/health.json`, with `mode: "replay"` |
   | `GET /api/summary` | `api/summary.json` |
   | `GET /api/results` | `api/results.json` |
   | `GET /api/training/{run_id}` | `api/training/<run_id>.json` |
   | `GET /api/episodes` | `api/episodes.json`, all rows |
   | `GET /api/episodes/{id}` | `api/episodes/<id>.json`, one per game |

2. **One setting in `web/js/api.js`:** read from the live API or from the exported files. No other page code should know which is in use.
3. **Filter and page the Replay table in the browser**, since there is no server to do it.
4. **Use relative links.** A project site is served under `/<repository>/`, so a path such as `/css/app.css` would break.
5. **Bundle the fonts** or use system fonts. The prototype loads them from Google; plan rule 8 and TU1.2 (`test_no_external_requests`) forbid this.
6. **Disable live controls** and give the reason, as replay-only mode already requires (plan rule 5).
7. **Publish** the exported folder with GitHub Pages. To update, run the export and publish again.

Suggested extra tests: every exported file equals the matching API response, and the site works from a subfolder with no server.

### What to leave out of the export

Leave out `prompt`, `action_token_ids` and `old_logprobs`. The timeline does not show them, and the prompts make up most of the size:

| Player (100 level-1 test games) | Recorded | Without those fields |
|---|---|---|
| Random | 23.6 MB | 2.6 MB |
| Untrained | 11.7 MB | 1.6 MB |
| Trained | 1.8 MB | 0.4 MB |
| **Total** | **37.1 MB** | **4.6 MB** |

Do not export model weights, optimiser files, training or validation games, or `config.json` files without reading them first.

## Data caveats

- **Episode ids repeat across players.** Each run uses ids like `L1_s1200000_r0`, so the API and file names must also include the run or player.
- **Valid commands are not a separate field.** They exist only inside the saved prompt. To show them in Replay, extract them before dropping the prompt.
- **The random baseline on the laptop is out of date.** It was made on 2026-11-27, before the level-1 games were regenerated with shorter goal
  text (2026-12-05). DECISIONS.md says it was re-run, but that run is not on the laptop. The random player ignores the goal, so its win rate
  should hold, but Replay would show the old goal text. Re-run it (CPU only) or copy the newer run before publishing.
- **The random baseline has no rewards.** `reward` is empty on all 4,489 of its turns; show "not recorded", not 0.
- **Turn records have no `outcome`.** Derive won, lost or turn limit from the episode record.
- **Test games only.** Replay and Results must not show training or validation games (TU5.3).
- **Which untrained run to show:** `llm_baseline_v3`. It was run with the same settings as `grpo_A_test`. The older baselines are earlier runs.

## Presentation caveats

- **Little reasoning to show.** The prototype makes the model's thinking the largest thing on screen. The trained model's real replies average
  about 7 words, and those read simply state the command twice (untrained: about 9 words). Lead with actions and outcomes.
- **Strongest level-1 story:**

  | Test games, level 1 | Random | Untrained | Trained |
  |---|---|---|---|
  | Win rate [95% CI] | 0.27 [0.19, 0.36] | 0.73 [0.64, 0.82] | 0.99 [0.97, 1.00] |
  | Mean turns on wins | 31.1 | 17.1 | 5.5 |

- **Good side-by-side games:** the untrained and trained runs cover the same 100 games. The trained model alone won 27 of them.
  Say that these were picked, and also show game 1200043, the one it lost and the untrained model won.
- **Compare recorded games, not chances.** Each player has one recorded attempt per game, so one replay shows an example, not that game's win rate.
- **Never show sample numbers as real** (plan rule 4). If the prototype stays online, restore its banner.

## Workarounds at a glance

| Limitation | Workaround |
|---|---|
| Pages cannot run FastAPI | Export the API's responses as JSON files |
| No GPU for live play | Step through recorded games, alone or side by side |
| Laptop GPU too small | Run on the workstation and forward the port |
| UI not built, level 2 not trained | Build on level-1 results now; export again after level 2 |
| Short reasoning text | Lead with commands, outcomes and turns to win |

## Before anything goes public

- [ ] The human approves public hosting. The plan's default (U-4) is not to host.
- [ ] Check whether GitHub Pages is already serving `index.html` from `main`. If so, visitors see made-up numbers without the banner.
- [ ] Random baseline re-run or replaced.
- [ ] No sample data, or a visible banner wherever there is some.
- [ ] Exported files read for private details, such as user names or machine paths.
- [ ] Every number matches its source file in `runs/` (TU5.1).
- [ ] If the repository is private, check that the GitHub plan supports Pages. The site itself may still be public.

## Suggested order

1. **U0:** API, data shapes and tests, on fixtures. Needs `fastapi` and `uvicorn`, which are not in the `fagent` environment; the human installs them.
2. **U1 and U2:** app pages, Replay, Overview and Results.
3. **Replay part of U5, plus the static export,** on real level-1 data. This version can go on GitHub Pages.
4. **Level 2:** train, evaluate, export again.
5. **U3 and U4:** live Play and Compare, only if a live demonstration is wanted. Build with the mock; use a GPU for the final check.

This moves the replay part of U5 ahead of U3 and U4, and starts it before core Phase 6, which the plan lists as a dependency.

### Results still needed for level 2

| Player | Level 1 test | Level 2 test |
|---|---|---|
| Random | re-run (see Data caveats) | to run |
| Untrained | done | to run |
| Phase 4 adapter | done | to run |
| Level 2 adapter | to run (has it forgotten level 1?) | to run |

## Decisions needed

| # | Decision | Suggestion |
|---|---|---|
| 1 | Host publicly on GitHub Pages? | Yes, with real level-1 results only |
| 2 | Add the static export to the plan? | Built at the human's request; BUILD_PLAN.md not updated yet |
| 3 | Build U5's replay part before U3 and U4? | Yes |
| 4 | Is live Play needed, and where would it run? | Later, on the workstation |
| 5 | Remove the made-up prototype from `index.html` on `main`? | Restore the banner now; replace the page when the real one is ready |
