# Phase 4 runbook: GRPO training on a remote GPU machine

Target: the RTX 4090 workstation (24 GiB). Every command runs from the repository root unless it says otherwise.
Steps 1–4 are one-off setup, step 5 checks the machine, step 6 is the A4.1 smoke run, step 7 is the A4.2 full run,
and step 8 copies results back. Do not start step 7 until steps 5 and 6 pass.

---

## 0. On the laptop: get the code onto the remote

The Phase 4 code is in the `v0.0` branch, and `runs/` and `data/` are gitignored, so only code travels through git.

```bash
git push origin v0.0
```

## 1. Remote prerequisites

| Need | Check |
|---|---|
| NVIDIA driver + a CUDA GPU with ≥ 24 GiB | `nvidia-smi` |
| System packages for TextWorld | `sudo apt install -y build-essential libffi-dev python3-dev curl git` |
| conda | `conda --version` |
| Disk: ~6 GB model cache, ~150 MB games, ~1 GB checkpoints and logs | `df -h ~` |
| `tmux` (the full run takes ~16 h; it must survive SSH disconnects) | `tmux -V` |

## 2. Code

```bash
# first time
git clone https://github.com/shastripawas/agent-arena.git FA_Exp_1 && cd FA_Exp_1
git checkout v0.0
# later
cd FA_Exp_1 && git fetch && git checkout v0.0 && git pull
git log -1 --oneline        # note the commit; train_grpo.py records it in config.json
```

## 3. Environment (you manage it; these are the commands)

**Workstation that already has the `fagent` env** (from Phases 2–3, with the fast kernels):

```bash
conda activate fagent
pip install -e .            # re-link the package in this checkout (cheap; picks up new modules)
python -c "import torch, transformers, peft, textworld, fla, causal_conv1d; \
print(torch.__version__, transformers.__version__, peft.__version__, textworld.__version__, torch.cuda.get_device_name())"
```

Expected versions (laptop env, `requirements.lock`): torch 2.15.0, transformers 5.24.1, peft 0.22.0, textworld 1.7.0.
A different minor version is fine if step 5 passes.

**Fresh machine:**

```bash
conda create -n fagent python=3.11 -y && conda activate fagent
pip install -r requirements.txt
pip install -e .
# fast kernels for Qwen3.5's linear-attention layers: 5.5x faster training, same memory (handoffs/phase_3.md addendum)
pip install flash-linear-attention
pip install causal-conv1d --no-build-isolation   # compiles; needs nvcc matching torch's CUDA version
```

Without the kernels everything still runs, but a step takes ~21–28 min instead of ~10–11 min, so the 16 h budget
gives ~40 batches instead of ~90.

Optional: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (put it in `~/.bashrc`). Sequence lengths change
every micro-batch, and this reduces memory fragmentation.

## 4. Model and games

```bash
# model (skip if the HF cache already has it; set HF_HOME first if the home disk is small)
hf download Qwen/Qwen3.5-2B          # older huggingface_hub: huggingface-cli download Qwen/Qwen3.5-2B

# games: regenerate from scratch. make_games.py SKIPS files that exist, so old games built before
# only_last_action (2026-12-05) would silently survive. Move them aside first.
[ -d data/games ] && mv data/games data/games.old_$(date +%Y%m%d)
python scripts/make_games.py          # ~15 min, also checks every walkthrough wins
ls data/games/level_1/train/*.z8 | wc -l    # 199 (200 minus excluded seed 1000183)
ls data/games/level_1/val/*.z8   | wc -l    # 50
ls data/games/level_1/test/*.z8  | wc -l    # 100
```

## 5. Check the machine (about 10 minutes)

```bash
pytest -m "not gpu and not slow" -q                    # expect: 192 passed
pytest tests/phase4_grpo/test_gpu.py -m gpu -s         # expect: 2 passed; NOTE THE PRINTED NUMBERS
```

What the two GPU tests print, and what to do with it:

| Test | Prints | Pass | If it fails |
|---|---|---|---|
| `test_batched_scoring_matches_per_turn` | mean and max \|diff\| between left-padded batch scoring and per-turn scoring | mean < 1e-2, max < 0.1 | **Stop.** Left padding is not handled correctly by the linear-attention layers; training log-probs would be wrong. Send me the numbers. |
| `test_train_step_memory` (= T2.6 for Phase 4) | peak GiB, rollout s, update s for 8 games × G 8 at the 30-turn cap | finishes; first ratio ≈ 1.0 | OOM: lower memory via `--set micro_batch_tokens=2500` or `--set gen_batch=48` in steps 6–7, and tell me which half (rollout or update) ran out |

Copy the printed lines into the Phase 4 handoff (T2.6 is still listed as open).

## 6. A4.1 smoke run: one game (about 40 min)

Game **1000062**: in the Phase 3 signal check, 4 of 8 baseline rollouts won within 30 turns, so a group has signal and
there is room to improve.

```bash
tmux new -s a41
conda activate fagent
python scripts/train_grpo.py --run-id smoke_A41 --game-seed 1000062 \
  --set games_per_step=1 --set group_size=16 --set minibatches=1 \
  --set total_batches=20 --set val_every=1000 --set checkpoint_every=5 \
  2>&1 | tee runs_smoke_A41.log
# detach: Ctrl-b d      reattach: tmux attach -t a41
```

Each batch is 16 episodes of the same game with one update (on-policy, ratio = 1, as decided).

**Watch it** (any shell, while it runs):

```bash
python - <<'EOF'
import json
for ln in open("runs/smoke_A41/metrics.jsonl"):
    r = json.loads(ln)
    if r["kind"] != "train": continue
    print(f"{r['batch']:>3} return {r['mean_return']:.3f} win {r['win_rate']:.2f} invalid {r['invalid_rate']:.3f} "
          f"zero-var {r['frac_zero_variance']:.2f} nll {r['token_nll'] or 0:.3f} ratio1 {r.get('upd_first_ratio_mean', 1):.4f} "
          f"gnorm {r.get('upd_grad_norm', 0):.3f} roll {r['rollout_s']}s upd {r['update_s']}s")
EOF
```

**Pass:** mean return clearly rises above where it starts (about 0.45 at the start: half the rollouts win), e.g. the
mean of batches 16–20 is well above that of batches 1–5, and the win rate heads toward 0.8 or more. That proves the
whole chain (rollouts → advantages → loss → LoRA → behaviour) works on the real model.

**Also test a real resume** (BUILD_PLAN §6, open since Phase 3): after batch 10 (a checkpoint is written at 5, 10, 15, 20),
press Ctrl-C, then run exactly the same command again. It must print `resuming smoke_A41` and continue at batch 11 with no
duplicate batch lines in `metrics.jsonl`.

**If it is flat after 20 batches,** look before changing anything, in this order:

| Look at | Meaning | Next |
|---|---|---|
| `ratio1` far from 1.0000 | old and new log-probs disagree before any update | **Stop.** A scoring bug; send me the log |
| `zero-var` = 1.00 on most batches | every group all won or all lost: no signal | pick another mixed game (1000037, 1000085, 1000122) |
| `gnorm` ≈ 0 | advantages or gradients not reaching the adapter | send me the log |
| all of the above look normal | learning rate too small for 20 updates | new run id with `--set lr=3e-5` |

Training does not save trajectories (the metrics file is the record). To read what the trained model does, run an
evaluation with the trained adapter after step 8. That needs an `--adapter` option for `run_eval.py`, which I add before A4.3.

## 7. A4.2 full run (about 16 h)

Only after step 6 passes.

```bash
tmux new -s grpo
conda activate fagent
python scripts/train_grpo.py --run-id grpo_A 2>&1 | tee -a runs_grpo_A.log
```

Settings: `configs/train_grpo.yaml` as committed: 90 batches of 16 games × G 8, 30-turn cap, 96 reply tokens, 2 updates
per batch, std floor 0.1, clip 0.2, lr 1e-5 (or what A4.1 showed works; pass it with `--set lr=...` and note it).
Validation every 5 batches on 50 val games (cap 50, 256 tokens), ~4 min each.

**If it stops** (crash, reboot, SSH loss outside tmux): run exactly the same command. It resumes from `runs/grpo_A/ckpt`
(written every 5 batches and every 30 min), drops any metrics lines after that checkpoint, and replays the same games.

**Watch:** the step 6 script with `smoke_A41` replaced by `grpo_A`, plus the validation lines:

```bash
grep '"kind": "val"' runs/grpo_A/metrics.jsonl | python -c "
import sys, json
for ln in sys.stdin:
    r = json.loads(ln); print(r['batch'], 'val win', round(r['win_rate'], 3), 'invalid', round(r['invalid_rate'], 3))"
```

| Signal | Healthy | Act when |
|---|---|---|
| `ratio1` | 1.0000 ± 0.001 | any drift: stop, scoring bug |
| `upd_clip_frac` (second update) | < 0.1 | stays > 0.2, or `upd_approx_kl` keeps climbing → restart from `best/` with `--set minibatches=1` (decided fallback) |
| `nll` (≈ token entropy) | slow decline | collapses toward 0 within a few batches → rollouts becoming identical; stop and tell me |
| `zero-var` | 0.2–0.4 early | rises toward 1.0 → the train games are being memorised (all groups all-win) |
| `invalid` | falls | rises → the loss sign or advantages are wrong; stop |
| val win rate | rises, then flattens | **early stop allowed**: if 3 validations in a row (15 batches) do not beat the best, press Ctrl-C. `runs/grpo_A/best/` holds the best-on-val checkpoint |

Reference points: val is a different game set from test, but the test win rate at the 30-turn cap was 0.63 and at the
50-turn evaluation cap 0.74 [0.65, 0.83] (`runs/llm_baseline_v2`).

## 8. Copy results back

```bash
# on the laptop
rsync -avz <remote>:FA_Exp_1/runs/smoke_A41 <remote>:FA_Exp_1/runs/grpo_A runs/
rsync -avz <remote>:FA_Exp_1/runs_smoke_A41.log <remote>:FA_Exp_1/runs_grpo_A.log .
```

Also note for the handoff: the GPU test numbers from step 5, the wall-clock split (`rollout_s` vs `update_s`), any `--set`
used, and GPU hours.

**Next:** A4.3 evaluates `runs/grpo_A/best` on the 100 test games. `scripts/run_eval.py` cannot load a trained
adapter yet; I add that before A4.3. Training does not need it.
