# Level 2 games: what went wrong and how the level was changed

Investigated 2026-12-29 and 2026-12-30.

**Status:** changed on 2026-12-30. `configs/games/level_2.yaml` has the new setting, and `data/games/level_2` holds 350
new games. No model has played them yet. The original games, seed-search log and config are kept in
`data/games_backup/level_2_breadth3` (not in git).

## Summary

The untrained model won 1 of 50 level 2 validation games. The games themselves had two faults:

1. **The goal hid required steps.** It named only the last of three scored subquests, so a player could do what it
   said and still lose.
2. **Every game was the same puzzle.** All 350 games had the same solution, apart from names, directions and where
   the key was.

Both came from asking for three subquests (`quest_breadth: 3`). The fix was `quest_breadth: 2`, plus a check
that rejects games where a point depends on a door.

## The original setting

| Setting | Value |
|---|---|
| Rooms / objects | 4 / 6 |
| Quest length | 8 moves |
| Subquests (`quest_breadth`) | 3, one point each; all three needed to win |
| Goal text (`only_last_action: true`) | names only the last action |
| Turn cap | 50 |

Three scoring moves were chosen so that turn-level credit (option C) could differ from episode-level credit (option A).

## Symptoms

The baseline run `l2_untrained_val` gave:

- win rate 0.02 (95% interval 0.00 to 0.06)
- mean normalised score 0.52
- 32 of 50 episodes ending on 2 of 3 points

The model often got most of the way and then stalled. There had also been an earlier sign: `tw-make` could not produce
a usable game for 1,136 of the 1,486 seeds in the three splits.

## Diagnosis

1. **Read the transcripts.** In seed 2100005 the goal was to make sure the door was locked with the key. The model took
   the key and locked the door on turn 23, but got no point and did not win.
2. **Read the win conditions in the game files.** The last subquest also required the player to be in the room on the
   far side of the door. The first required the door to be closed from the start room.
3. **Replayed fixed plans in all 350 games:**

   | Plan | Score | Wins |
   |---|---|---|
   | Official walkthrough | 3/3 | 350 of 350 |
   | Take key, lock the door from the start room | 2/3 | 0 of 350 |
   | Take key, go through the open door, close it, lock it | 2/3 | 0 of 350 |

4. **Checked the baseline for the same mistake.** 18 of the 49 lost episodes had locked the door: 12 only from the
   start-room side, and 6 from the far side but without all three points. The other 31 never locked it, so the hidden
   steps do not explain every loss.
5. **Compared solutions across levels.** Level 1 has 33 different action sequences in 350 games. Level 2 had one.
6. **Changed one generator setting at a time** (4 rooms, 6 objects, a few new games each):

   | Length | Subquests | Games built | Different solutions |
   |---|---|---|---|
   | 8 | 1 | 14 of 14 | 13 |
   | 8 | 2 | 13 of 14 | 11 |
   | 8 | 3 | 2 of 13 | 1 |
   | 9 or 10 | 3 | 3 of 24 | the same recipe with extra moves in front |
   | 4 to 7 | 3 | 0 of 52 | none |

   These samples are small, and seeds taking over 6 seconds were cut off, so rarer solutions may exist.

## Causes

### One solution for every game

TextWorld builds a quest backwards from its last action. Each extra subquest must be something a later step depends on.
Few actions depend on several things at once. Locking a door does: the player needs the key, and the door must be
closed. With three subquests in 8 moves, the only solution seen was:

`close door > go > take key > go back > open door > go through > close door > lock door`

A model could memorise this and score well on the test split without getting better at exploring.

### Goals that hid required steps

The goal described only the final lock. It left out two things the player could not infer:

- **Closing the door from the start room first.** The goal mentioned closing in only 3 of 350 games.
- **Locking from the far side.** The goal did not name the far room in 164 of 350 games.

Showing only the last action is not a fault in itself. It became one here because a door can be closed and locked from
two rooms, and only one of them counted.

## The change

| Setting | Before | After |
|---|---|---|
| `quest_breadth` | 3 | **2** |
| `only_last_action` | true | true (kept) |
| Rooms, objects, quest length, turn cap | 4, 6, 8, 50 | unchanged |
| Seed search | walkthrough wins, expected max score | the same, **plus reject games where any point depends on a door** |

**Why the goal stays short.** Showing the full goal was tried on the same 20 seeds. It listed all 8 moves in order,
which would test following instructions rather than exploring.

### Trial on 20 games

Seeds 2900000 to 2900019, outside every split:

| Check | Original games | Trial games |
|---|---|---|
| Seeds that give a usable game | 350 of 1,486 | 19 of 20 |
| Different solutions | 1 in 350 games | 15 in 20 games |
| Points | 3, at moves 1, 3 and 8 | 2, the first at move 1 to 5 and the second at move 8 |
| Games ending on a door | 350 of 350 | 0 of 20 |

In all 20 games the first point is for something the player needs anyway, such as picking up a required item. The one
unusable game (2900002) has a "box" and a "TextWorld box", which the game cannot tell apart in one command. The seed
search already rejects such games.

### Result on the full set

The search tried 480 seeds: 447 were usable, 30 scored on a door and 3 had a walkthrough that fails. The first 200 / 50
/ 100 usable games of each split were kept, which leaves 22 excluded seeds inside the splits (1,136 before).

| Check on the 350 new games | Result |
|---|---|
| Walkthrough wins, with 2 points | 350 of 350 |
| Different solutions | 69 (54 in train, 25 in val, 42 in test) |
| Most common solution | 48 of 350 games |
| Points that depend on a door | 0 games |
| First point can be skipped and the goal still completed | 0 games |
| First point | move 1 to 5 |
| Moves in the solution | 8 in 345 games; 2 to 5 in the other 5 |

The skip check replays each walkthrough without its first scoring move. In the original games that move could be
skipped, which is how a player could complete the goal and still lose.

### Limits

- There are two scoring moves instead of three, so there is less mid-game signal for comparing options A and C. In 102
  games the first point comes on the first move of the solution.
- Five games ask the player to eat something and take only 2 to 5 moves: 2000086, 2000111, 2000140, 2100028, 2200048.
- 88 of the 100 test games have a solution sequence that also appears in train. The rooms, objects and layout differ,
  but the test split does not measure new kinds of puzzle.
- The difficulty for the model is unknown. The 0.02 baseline does not carry over.

## Remaining steps

1. On the workstation, move the old `data/games/level_2` folder away **before** building. 65 of the new games have the same
   seed number, and so the same file name, as an old one, and `make_games.py` skips files that already exist.
2. Build with `python scripts/make_games.py --level 2`.
3. Rerun the level 2 GPU tests and the untrained baseline on the validation games, under a new run ID.
   `l2_untrained_val` belongs to the original games, even where the seed numbers match.
4. Confirm the difficulty and the turn cap.

## Lessons for later levels

- Check that the most direct reading of the goal can win, not only that the walkthrough does.
- Count the different solutions before accepting a set of games.
- Treat a high rate of failed seeds as a warning that the setting is too restrictive.
