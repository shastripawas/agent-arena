# Foundation Agent

An LLM agent (Qwen3.5-2B + LoRA) trained with multi-turn GRPO to play procedurally generated
TextWorld games. The plan, phases and tests are in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

## Install (local, conda)

```bash
sudo apt update && sudo apt install -y build-essential libffi-dev python3-dev curl git   # TextWorld needs these
conda create -n fagent python=3.11 -y
conda activate fagent
pip install -r requirements.txt
pip install -e .          # makes `import fagent` work
```

## Run tests

```bash
pytest -m cpu -q                  # fast suite, under a minute, run on every commit
pytest tests/phase0_env -q        # whole phase including slow tests (T0.6 takes about 1 minute)
```

Markers: `cpu` (fast), `slow` (no GPU, minutes), `gpu` (needs CUDA; Colab/Kaggle).

## Generate and play a game by hand

```bash
tw-make custom --world-size 2 --nb-objects 3 --quest-length 4 --seed 1000000 --output data/try/seed_1000000.z8
tw-play data/try/seed_1000000.z8
```

## Layout

| Path | What |
|---|---|
| `configs/games/level_N.yaml` | Difficulty settings and seed ranges per level |
| `src/fagent/envs/` | Game generation, seed splits, environment wrapper |
| `src/fagent/utils/config.py` | YAML to dataclass loading |
| `tests/phaseN_*/` | Tests per phase, IDs as in the build plan |
| `notebooks/` | Colab (debug) and Kaggle (train) entry points: clone, install, call scripts |
| `data/`, `runs/` | Generated games, trajectories, run outputs (git-ignored) |
| `handoffs/` | One handoff file per completed phase |

## Working files

`MENTOR_STATE.md` (progress), `LEARNING_LOG.md` (what was hard), `DECISIONS.md` (dated decisions).
