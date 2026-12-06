# Phase 2 LLM baseline: failure findings (A2.3)

Date: 2026-12-06. Written by the mentor at the human's request; not yet reviewed by the human.
Run: `llm_baseline`, untrained Qwen3.5-2B with a fresh LoRA adapter, level 1 test split, 100 games, 1 rollout each,
50-turn cap, valid commands shown, goal names only the last quest action.
Data: `data/trajectories/llm_baseline/episodes.jsonl`, `runs/llm_baseline/metrics.json`. Short table version: `runs/llm_baseline/failure_taxonomy.md`.

## Summary

The untrained model wins 79 of 100 games (0.79 [0.71, 0.87]) against random's 0.27 [0.19, 0.36]. All 21 losses run out the 50-turn cap; none ends in a lost state. The model never fails because a task is impossible. It fails because it wastes turns.

The four main ways it wastes turns:

1. **It forgets what it did.** 62% of turns see a shortened history, so the model repeats and undoes its own actions.
2. **Format errors.** 8.7% of turns have no usable `COMMAND:` line, so nothing reaches the game.
3. **Commands the game does not accept.** 23% of parsed commands are not in the valid list. Some are made-up verbs, some are natural English instead of the game's exact phrasing, and some are copied from the system prompt's examples.
4. **Planning mistakes.** It uses the wrong object, leaves the key behind, or undoes progress it has made.

The first finding is a prompt problem, not a model problem, and should be fixed before any training.

## Method

- **Sample read:** 20 episodes, made of 14 losses (random, seed 0, out of 21) and the 6 slowest wins.
  - Losses: L1_s1200058, 063, 020, 047, 074, 071, 042, 095, 033, 044, 039, 049, 031, 027.
  - Slow wins: L1_s1200009 (49 turns), 099 (43), 006 (42), 087 (41), 021 (39), 026 (39).
- **Counts:** a script counted per-episode flags: invalid turns, commands not in the valid list, "not a verb I recognise" replies, back-and-forth moves, unlock-then-lock pairs, repeats and replies at the token cap. The categories and examples were then checked by reading each episode's goal and command sequence. Undoing progress, wrong objects and a key left behind were judged by reading.
- **Run-wide figures:** "all 100 episodes" numbers are per turn over the whole run (2,516 turns, 2,298 parsed commands).
- "Count / 20" means the number of sampled episodes showing the behaviour at least once.

## Finding 1: the history is cut short, so the model forgets what it did

**Evidence.** 1,553 of 2,516 turns (62%) have `history_truncated = true`. Truncation starts as early as turn 4. All 20 sampled episodes are affected.

**Cause.** `history_budget` is 400 tokens (`configs/prompt.yaml`). Each game reply in the history carries clutter:

- the opening observation starts with a large ASCII "TextWorld" banner;
- every reply ends with a prompt line padded with about 128 spaces, then the status line `-= Room =-score/moves` (for example `-= Studio =-0/5`).

That clutter is fed in as-is, so a single turn costs many tokens and only a few turns fit. The model then sees only its last few moves.

**What it looks like.** In L1_s1200008 (goal: rest the cane on the workbench), the model unlocks the locker, puts the latchkey on the workbench, takes it back, locks the locker, and repeats this cycle three times. It never opens the locker, where the cane presumably is. Between cycles it walks north and south 10 times. Each cycle looks reasonable given only the last few turns.

**Effect.** This is probably the largest single cause of the loops and undone progress in Finding 4. It also matters for training: a policy cannot learn a multi-step plan if it never sees its earlier steps.

**Side note.** The status line `0/5` is score/moves. A model may read it as progress toward the goal; it is noise either way.

## Finding 2: format errors (no `COMMAND:` line)

**Evidence.** 218 invalid turns over the run (8.7% of turns); 80 of 100 episodes have at least one. 19 of the 20 sampled episodes have one.

| Kind of invalid output | Turns | Share |
|---|---|---|
| A bare command with no prefix (e.g. `go south`, `look`, `examine insect`) | 182 | 83% |
| Other (reasoning with no command line, empty or rambling replies) | 28 | 13% |
| Reply cut at the 256-token cap | 5 | 2% |
| `COMMAND:` present but mid-line, not at the start of a line | 3 | 1% |

**What it looks like.** In L1_s1200058 (goal: deposit the bug into the safe), 10 of 50 turns are invalid, including two in a row at turns 22–23 and 44–45. In L1_s1200091 the reply ends `…I need to execute one of these to complete the task. COMMAND: take glove from trunk`. The command is right, but it does not start a line, so the parser rejects it.

**Why it matters.** Most of these turns hold a sensible command; the model simply skipped the prefix. A formatting slip costs a whole turn. This failure is cheap to remove, either with training (an invalid penalty or an SFT warm-start) or with prompt wording.

**Not recommended without a decision:** relaxing `parse_command` to accept bare commands. It would remove most of this category at once, but it changes the T1.1 contract and the rollout format the training will see.

## Finding 3: commands the game does not accept

**Evidence.** 534 of 2,298 parsed commands (23%) are not in the "Valid commands" list shown in the prompt. All 20 sampled episodes contain some, and 15 of 20 contain at least one command the game answers with "That's not a verb I recognise." This finding has three parts.

### 3a. Made-up or malformed verbs (15 / 20)

Examples: `deposit`, `investigate`, `try lock`, `call it back to the lock` (L1_s1200058, L1_s1200042); `goTo west`, `<look at locker>`, `hide` (L1_s1200044); `saddle the hunter`, `go through the locker` (L1_s1200071); `verify inverse lock`, `check safety` (L1_s1200026). The valid list is in the prompt but the model does not stick to it.

### 3b. Natural English instead of the game's exact phrasing (4 / 20)

The game wants `insert X into Y` for containers, but the model writes `put book in cabinet` (L1_s1200020), `put teacup in locker` (L1_s1200074), or `put controller on chest` (L1_s1200021, goal: place the controller *inside* the chest). L1_s1200021 wins only at turn 39. The exact phrase was in the valid list each time.

### 3c. Copies the system prompt's example commands (6 / 20; 34 turns over the run)

The system prompt gives examples: `take key`, `open chest`, `unlock door with key`, `put apple on table`. The model sends them word for word in rooms that have no door, chest or key. In L1_s1200042 it tries `unlock door with key` and `open chest` in the kitchen, which has neither. Variants appear in other games, such as `unlock door with passkey` (L1_s1200071, L1_s1200044).

**Why it matters.** Each rejected command wastes a turn, as a format error does. Over the run, off-list commands waste more than twice as many turns as format errors. Under the current design they are not counted as "invalid", because the reply parses fine.

## Finding 4: planning mistakes

### 4a. Undoes its own progress (10 / 20)

- L1_s1200026 (goal: open the American locker) unlocks the locker, then locks it again. It does this twice before finally opening it at turn 39.
- L1_s1200021 and L1_s1200095 keep putting the goal object back where it started, the bookshelf or the mantle.
- L1_s1200047, L1_s1200039 and L1_s1200049 lock a container straight after unlocking it.

Much of this follows from Finding 1: the model no longer sees that it has already done the step.

### 4b. Leaves the key behind or loses track of inventory (6 / 20)

L1_s1200042 (goal: make sure the type 3 locker is open) takes the type 3 latchkey from the chest, puts it straight back, then walks to the locker empty-handed. It does this again at turns 19–21 and 41–44. It never arrives at the locker holding the key. Similar patterns occur in L1_s1200008, 047, 044, 071 and 039. This is a two-room, multi-step dependency (get key → carry → unlock → open), which is exactly what turn-level credit assignment in Phase 5 targets.

### 4c. Wrong object for the goal (5 / 20)

- L1_s1200058: goal "deposit the bug into the safe". It picks up the bug, drops it, and puts the stick of butter in the safe instead.
- L1_s1200033: goal "rest the paper towel on the rack". It puts the latchkey on the rack.
- L1_s1200049: goal "put the mug into the cabinet". It inserts the keycard into the cabinet, and tries the mug only near the end.
- L1_s1200031 and L1_s1200099 spend many turns on a distractor object (the lampshade, the butterfly) before the goal object.

### 4d. Back-and-forth between rooms (13 / 20; 5 with three or more)

There are 90 back-and-forth pairs (`go north` then `go south`) over the run. The worst sampled cases are L1_s1200039 and L1_s1200087, with 8 pairs each. In L1_s1200087 most of the first 20 turns are `go east` / `go west`.

## Minor or absent failures

| Behaviour | Count / 20 | Run-wide | Comment |
|---|---|---|---|
| Reply cut at the 256-token cap | 2 | 5 turns | The cap is not a problem at this level; keep 256 |
| Parser name clash ("Which do you mean …?") | 0 | 0 | The Phase 1 worry ("locker" vs "type X locker") did not show up |
| Lost state (game over before the cap) | 0 | 0 | Level 1 games cannot be lost; every loss is a timeout |

## What to do in Phase 3

1. **Fix the prompt before anything else** (`configs/prompt.yaml` and the observation cleaning; needs approval):
    - strip the ASCII banner and the padded status line from observations before they enter the prompt;
    - raise `history_budget` (tokens), and check how many turns now fit;
    - replace the example commands with placeholders (`take <object>`, `unlock <container> with <key>`);
    - say that commands must be copied exactly from the valid list;
    - restate the output format at the end of the user message, closest to where the model starts writing.
2. **Re-run the LLM baseline** with the fixed prompt. That run becomes the reference for training. The win rate will probably rise, which shrinks the headroom; watch whether the interval still leaves room below 1.0.
3. **Decision 4 (reward constants).** The default invalid penalty `c = 0.02` hits only unparseable replies (8.7% of turns). Decide whether a command the game rejects (23%) also counts as invalid. Consider a step cost only if back-and-forth moves persist after the prompt fix.
4. **Decision 3 (SFT warm-start).** A commands-only warm-start on train-seed walkthroughs would directly teach the `COMMAND:` format (Finding 2) and the game's exact phrasing (3a–3c).
5. **Leave to RL:** wrong object, key left behind and undone progress (Finding 4). These are what episode-level (Phase 4) and turn-level (Phase 5) training are meant to fix. Re-check them after the prompt fix, because part of Finding 4 should disappear with it.
