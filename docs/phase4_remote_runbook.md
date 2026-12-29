# Phase 4 GRPO training: setting up a remote machine from scratch

As of 2026-12-24. This takes a bare Linux GPU machine to a running Phase 4 training job: about 1 hour of setup and
checks, then a 40-minute smoke run (A4.1), then a ~16-hour full run (A4.2). Every command runs from the repository root
unless it says otherwise. **Do not start step 9 until steps 7 and 8 pass.**

The times are the estimates made before the first run. On an RTX 4090, `grpo_A` (2026-12-23) took about 5.4 h for all 90
batches, because episodes got shorter as the model improved. Results: `handoffs/phase_4.md`.

| Step | What | Time | Stop if |
|---|---|---|---|
| 1 | Push the code from the laptop | 1 min | |
| 2 | System prerequisites | 10–20 min | no GPU in `nvidia-smi` |
| 3 | Clone the repository | 1 min | |
| 4 | Python environment | 10–20 min | version check fails |
| 5 | Download the model | 5 min | |
| 6 | Generate the games | ~15 min | counts differ from 199 / 50 / 100 |
| 7 | Verify the machine | ~10 min | any test fails |
| 8 | A4.1 smoke run (one game) | ~40 min | return does not rise |
| 9 | A4.2 full run | ~16 h | see step 10 |
| 10 | Monitoring and troubleshooting | | |
| 11 | Copy results back | 5 min | |
| 12 | A4.3 test-set evaluation | ~15 min | |

## What you need

| Item | Minimum | Notes |
|---|---|---|
| GPU | 24 GiB, bfloat16 (RTX 4090, A5000, L4 24 GB, A10G) | Settings were measured on an RTX 4090. A 16 GB T4 needs smaller batches (step 10). |
| OS | Ubuntu 22.04 or 24.04 (any recent Linux with apt works with small changes) | |
| Disk | 15 GB free | model ~5 GB, conda env ~8 GB, games 150 MB, checkpoints ~1 GB |
| RAM | 32 GB | 128 TextWorld games run at once during rollouts |
| Access | SSH, `sudo` for system packages | |

---

## 1. Push the code (on the laptop)

The Phase 4 code lives on the `v0.0` branch. `data/` and `runs/` are gitignored, so only code travels through git;
games are regenerated on the remote (step 6) and results are copied back (step 11).

```bash
cd ~/Projects/FA_Exp_1
git status                 # everything for Phase 4 committed?
git push origin v0.0
```

## 2. System prerequisites (on the remote)

### 2.1 GPU driver

```bash
nvidia-smi
```

It should list the GPU and a driver version. If the command is missing:

```bash
sudo apt update
sudo ubuntu-drivers install       # installs the recommended NVIDIA driver
sudo reboot
# after reconnecting:
nvidia-smi
```

The driver must support the CUDA version PyTorch was built for. The laptop's torch 2.15.0 wheel uses CUDA 13.2
(`torch.version.cuda`), which needs a recent driver. If `nvidia-smi` shows a lower "CUDA Version" than the wheel, update
the driver, or install the torch wheel for an older CUDA (step 4.2).

### 2.2 System packages

```bash
sudo apt update
sudo apt install -y build-essential libffi-dev python3-dev curl git tmux rsync
```

TextWorld needs the first four to build games; `tmux` keeps training alive when SSH drops.

### 2.3 Miniconda

Skip if `conda --version` already works.

```bash
cd ~
curl -LO https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
exec bash                  # reload the shell so `conda` is on PATH
conda --version
```

### 2.4 Optional: memory allocator setting

Sequence lengths change with every micro-batch; this setting reduces GPU memory fragmentation.

```bash
echo 'export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' >> ~/.bashrc
source ~/.bashrc
```

## 3. Clone the repository

```bash
cd ~
git clone https://github.com/shastripawas/agent-arena.git FA_Exp_1
cd FA_Exp_1
git checkout v0.0
git log -1 --oneline       # note this commit; train_grpo.py also records it in config.json
```

Later updates: `cd ~/FA_Exp_1 && git fetch && git checkout v0.0 && git pull`.

## 4. Python environment

### 4.1 Create the env

```bash
conda create -n fagent python=3.11 -y
conda activate fagent
```

### 4.2 Install packages, pinned to the versions the tests passed with

```bash
pip install "torch==2.15.0" "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0" "textworld==1.7.0"
pip install -r requirements.txt      # the rest (pyyaml, pytest, numpy); already-pinned packages stay
pip install -e .                     # makes `import fagent` work from this checkout
```

If the driver is too old for the default torch wheel (step 2.1), install torch from the PyTorch index for a lower CUDA
version first (see pytorch.org "Get started" for the exact `--index-url`), then run the remaining lines.

### 4.3 Fast kernels for Qwen3.5's linear-attention layers

Without them, everything works but training is about 5.5× slower: ~21–28 min per batch instead of ~10–11, so the
16-hour budget gives ~40 batches instead of ~90 (handoffs/phase_3.md addendum).

```bash
pip install flash-linear-attention
pip install causal-conv1d --no-build-isolation
```

`causal-conv1d` may compile from source. That needs the CUDA compiler matching torch's CUDA version:

```bash
python -c "import torch; print(torch.version.cuda)"     # e.g. 13.2
nvcc --version || conda install -y -c nvidia cuda-nvcc=13.2 cuda-toolkit=13.2   # use the version printed above
pip install causal-conv1d --no-build-isolation
```

### 4.4 Check the environment

```bash
python - <<'EOF'
import torch, transformers, peft, accelerate, textworld
print("torch", torch.__version__, "cuda", torch.version.cuda, "| gpu:", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "| peft", peft.__version__, "| textworld", textworld.__version__)
print("bf16:", torch.cuda.is_bf16_supported())
import fla, causal_conv1d; print("fast kernels: ok")
import fagent; print("fagent:", fagent.__file__)
EOF
which tw-make
```

Expected: torch 2.15.0, transformers 5.24.1, peft 0.22.0, textworld 1.7.0, `bf16: True`, `fast kernels: ok`, `fagent`
pointing into `~/FA_Exp_1/src`, and a path for `tw-make`.

## 5. Download the model

The model is public; no Hugging Face login is needed. If the home disk is small, point the cache elsewhere first.

```bash
# optional: export HF_HOME=/path/with/space/hf && echo "export HF_HOME=$HF_HOME" >> ~/.bashrc
hf download Qwen/Qwen3.5-2B        # older huggingface_hub: huggingface-cli download Qwen/Qwen3.5-2B
```

## 6. Generate the games

```bash
python scripts/make_games.py       # level 1, all splits, ~15 min; checks every walkthrough wins
ls data/games/level_1/train/*.z8 | wc -l    # 199  (200 seeds minus excluded seed 1000183)
ls data/games/level_1/val/*.z8   | wc -l    # 50
ls data/games/level_1/test/*.z8  | wc -l    # 100
```

`make_games.py` skips files that already exist. On a machine that has an older `data/games` (built before
`only_last_action`, 2026-12-05), move it aside first: `mv data/games data/games.old`.

## 7. Verify the machine

### 7.1 CPU tests (about 30 s)

```bash
pytest -m "not gpu and not slow" -q
```

Expected: `212 passed, 6 deselected` (2026-12-24).

### 7.2 GPU tests (about 10 min)

```bash
pytest tests/phase4_grpo/test_gpu.py -m gpu -s
```

Expected: `2 passed`. **Copy the printed lines into the Phase 4 handoff.**

| Test | Prints | Pass | If it fails |
|---|---|---|---|
| `test_batched_scoring_matches_per_turn` | mean and max \|diff\| between left-padded batch scoring and per-turn scoring, in float32 | mean < 1e-2, max < 0.1 | **Stop.** Left padding is mishandled in the linear-attention layers, so training log-probs would be wrong. Send the numbers to the mentor. (Rounding is not the cause: the test runs in float32, where it gives about 7e-4 mean and 2e-2 max.) |
| `test_train_step_memory` (T2.6 at the Phase 4 settings) | peak GiB, rollout seconds, update seconds for 8 games × G 8 at the 30-turn cap | finishes; first ratio within 0.001 of 1.0 | Out of memory: note whether it was during rollouts or the update, and use the smaller settings in step 10 for steps 8–9. |

The scoring test uses float32 because bf16 rounding alone gives a mean difference of about 2e-2 and a max of about 3e-1,
with or without padding (measured on an RTX 4090, 2026-12-23). Training still runs in bf16: `update()` packs the old and
new log-probs into the same batches, so this rounding largely cancels in the ratio.

Before 2026-12-23 the scoring test ran in bf16 and failed for this reason, and its model stayed on the GPU, so
`test_train_step_memory` then ran out of memory too. If you see both failures together, update the checkout.

## 8. A4.1 smoke run: one game (about 40 min)

Purpose: prove the whole chain (rollouts → advantages → loss → LoRA → behaviour) works on the real model before spending
16 hours. Game **1000062**: in the Phase 3 signal check, 4 of 8 baseline rollouts won within 30 turns, so every group has
signal and there is room to improve.

### 8.1 Start it

```bash
tmux new -s a41
conda activate fagent
cd ~/FA_Exp_1
python scripts/train_grpo.py --run-id smoke_A41 --game-seed 1000062 \
  --set games_per_step=1 --set group_size=16 --set minibatches=1 \
  --set total_batches=20 --set val_every=1000 --set checkpoint_every=5 \
  2>&1 | tee runs_smoke_A41.log
```

Detach with `Ctrl-b d`; reattach with `tmux attach -t a41`. Each batch is 16 episodes of the same game with one update
(on-policy: ratio = 1, decided 2026-12-22).

### 8.2 Watch it

Save this once as `~/watch.py`; it works for any run:

```bash
cat > ~/watch.py <<'EOF'
import json, sys
path = f"runs/{sys.argv[1]}/metrics.jsonl"
for ln in open(path):
    r = json.loads(ln)
    if r["kind"] == "val":
        print(f"    VAL  batch {r['batch']}: win {r['win_rate']:.3f}  invalid {r['invalid_rate']:.3f}")
        continue
    print(f"{r['batch']:>3} ret {r['mean_return']:.3f} win {r['win_rate']:.2f} inv {r['invalid_rate']:.3f} "
          f"zvar {r['frac_zero_variance']:.2f} nll {r['token_nll'] or 0:.3f} "
          f"ratio1 {r.get('upd_first_ratio_mean', 1):.4f} clip {r.get('upd_last_clip_frac', 0):.3f} "
          f"kl {r.get('upd_approx_kl', 0):.4f} gnorm {r.get('upd_grad_norm', 0):.3f} "
          f"roll {r['rollout_s']}s upd {r['update_s']}s")
EOF
python ~/watch.py smoke_A41
```

### 8.3 Pass rule

The mean return starts near 0.45 (half the rollouts win). It passes when the mean of batches 16–20 is clearly above the
mean of batches 1–5, and the win rate heads toward 0.8 or more.

### 8.4 Test a real resume

A real restore on the target machine has been open since Phase 3 (BUILD_PLAN §6). Checkpoints are written at batches
5, 10, 15 and 20.

1. After batch 10's line appears, press `Ctrl-C` in the tmux window.
2. Run exactly the same command again.
3. It must print `resuming smoke_A41` and continue at batch 11; `python ~/watch.py smoke_A41` must show each batch once.

### 8.5 If the return stays flat

Look before changing anything, in this order:

| Look at | Meaning | Next |
|---|---|---|
| `ratio1` not 1.0000 | old and new log-probs disagree before any update | **Stop**: scoring bug; send the log |
| `zvar` 1.00 on most batches | every group all won or all lost: no signal | another mixed game: 1000037, 1000085 or 1000122 |
| `gnorm` near 0 | gradients are not reaching the adapter | send the log |
| all of the above normal | learning rate too small for 20 updates | new run id with `--set lr=3e-5` |

## 9. A4.2 full run (about 16 h)

### 9.1 Start it

```bash
tmux new -s grpo
conda activate fagent
cd ~/FA_Exp_1
python scripts/train_grpo.py --run-id grpo_A 2>&1 | tee -a runs_grpo_A.log
```

If A4.1 needed a different learning rate, add `--set lr=<value>`; it is recorded in `runs/grpo_A/config.json`.

Settings come from `configs/train_grpo.yaml`:

| Setting | Value |
|---|---|
| Batches | 90, each 16 games × G 8 = 128 episodes |
| Turn cap / reply cap (training) | 30 turns / 96 tokens |
| Updates per batch | 2 (2 minibatches × 1 epoch) |
| Advantage std floor / clip | 0.1 / 0.2 |
| Learning rate | 1e-5 (AdamW on LoRA weights only) |
| Validation | every 5 batches, 50 val games, 50-turn cap, 256 tokens (~4 min) |
| Checkpoints | every 5 batches, every 30 min, after each validation; best-on-val kept in `runs/grpo_A/best/` |

### 9.2 If it stops

Crash, reboot, or `Ctrl-C`: run exactly the same command. It resumes from `runs/grpo_A/ckpt`, drops any metrics lines
written after that checkpoint, and replays the same training games, because each batch's games depend only on the seed and
batch number.

### 9.3 Early stopping

Allowed (decided 2026-12-06): if 3 validations in a row (15 batches) do not beat the best val win rate, press `Ctrl-C`.
The best-on-val checkpoint is already in `runs/grpo_A/best/`. The unused GPU time stays available for Phase 5.

## 10. Monitoring and troubleshooting

Check with `python ~/watch.py grpo_A` a few times per hour at first, then every few hours.

| Signal (watch.py column) | Healthy | Act when | Action |
|---|---|---|---|
| `ratio1` | 1.0000 ± 0.001 | any drift | stop: scoring bug |
| `clip` (second update) | < 0.1 | stays > 0.2, or `kl` keeps climbing | restart from `best/` with `--set minibatches=1` (decided fallback) |
| `nll` (≈ token entropy) | slow decline | collapses toward 0 within a few batches | stop: rollouts becoming identical |
| `zvar` | 0.2–0.4 early | rises toward 1.0 | train games memorised (all groups all-win); watch val, consider early stop |
| `inv` | falls | rises | stop: sign or advantage bug |
| VAL win | rises, then flattens | 3 validations without a new best | early stop (9.3) |

Reference: the untrained model's test win rate is 0.63 at the 30-turn cap and 0.74 [0.65, 0.83] at the 50-turn
evaluation cap (`runs/llm_baseline_v2`). Val is a different game set, so compare val with its own first value.

**Errors**

| Error | Fix |
|---|---|
| `torch.cuda.OutOfMemoryError` during rollouts | `--set gen_batch=48` (or 32; speed per turn is almost the same at 32) |
| `torch.cuda.OutOfMemoryError` during the update | `--set micro_batch_tokens=2500` |
| A 16 GB GPU (T4) | `--set gen_batch=32 --set micro_batch_tokens=1500`, set `dtype: float16` in `configs/model.yaml`; measure with step 7.2 first |
| `FileNotFoundError` naming game files | step 6 did not finish; re-run `python scripts/make_games.py` |
| `tw-make not on PATH` | the `fagent` env is not active: `conda activate fagent` |
| Warning that the fast path for linear attention is not available | step 4.3 failed; check `import fla, causal_conv1d` |
| Run continues from the wrong place | each run id has its own `runs/<id>/ckpt`; use a new `--run-id` to start fresh |

`--set` overrides change only that run; record any you use in the handoff.

## 11. Copy results back (on the laptop)

```bash
cd ~/Projects/FA_Exp_1
rsync -avz <user>@<remote>:FA_Exp_1/runs/smoke_A41 <user>@<remote>:FA_Exp_1/runs/grpo_A runs/
rsync -avz <user>@<remote>:FA_Exp_1/runs_smoke_A41.log <user>@<remote>:FA_Exp_1/runs_grpo_A.log .
```

Record for the Phase 4 handoff:

- the step 7.2 GPU test output (closes T2.6);
- the A4.1 curve and whether the resume test passed;
- the wall-clock split between rollouts and updates (`rollout_s`, `update_s` in `metrics.jsonl`);
- every `--set` used and why;
- GPU hours used;
- the commit hash from step 3.

## 12. A4.3: evaluate on the test set (about 3–13 min per run)

On the remote, from the repository root. The first command evaluates the best-on-val adapter, the second the untrained model:

```bash
python scripts/run_eval.py --policy llm --adapter runs/grpo_A/best --run-id grpo_A_test
python scripts/run_eval.py --policy llm --run-id llm_baseline_v3
```

Both write `runs/<run-id>/metrics.json` and `data/trajectories/<run-id>/episodes.jsonl`; copy both folders back. Use new run
ids if these already exist. Results on 2026-12-24: 0.99 [0.97, 1.00] trained, 0.73 [0.64, 0.82] untrained.
