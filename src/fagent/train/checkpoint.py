"""Save and resume training state.

Free GPU sessions end without warning, so training (Phase 4 on) must be able to stop and carry on
as if it never stopped. A checkpoint holds the adapter (never the multi-GB base model), the
optimiser, the step counter and every random-number generator's state.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

# Files of a checkpoint directory; meta.json is written last and marks it complete.
_FILES = ("adapter.pt", "optimiser.pt", "rng.pt", "meta.json")


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write everything needed to resume training at `step` into ckpt_dir.

    Contract
    - Saves: the trainable (adapter) parameters only, the optimiser state, the step, the
      Python, NumPy, torch CPU and (if present) CUDA random states, and `extra` (any
      JSON-serialisable training-loop state, e.g. the curriculum level).
    - Never saves frozen base-model weights.
    - A crash during saving never leaves a directory that load_checkpoint would accept as
      complete (write somewhere temporary, then move into place).
    - Overwrites an existing checkpoint at ckpt_dir.
    - Returns ckpt_dir.

    Tests: T3.7, test_checkpoint_adapter_only
    Stuck? Ask the mentor: "stuck save_checkpoint". Resources: KARPATHY-RECIPE, HF-HUB-UPLOAD
    """
    # MENTOR-WRITTEN (understanding mode)
    ckpt_dir = Path(ckpt_dir)
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    # Adapter only: the trainable parameters, by name (the frozen base is reloaded from the Hub).
    adapter = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(adapter, tmp / "adapter.pt")
    torch.save(optimiser.state_dict(), tmp / "optimiser.pt")  # Adam moments + per-param step
    torch.save(_rng_state(), tmp / "rng.pt")  # generator STATES (positions), not seeds
    (tmp / "meta.json").write_text(json.dumps({"step": step, "extra": extra or {}}, indent=2) + "\n")

    # Swap into place only once everything is written: a crash above leaves the old checkpoint.
    old = ckpt_dir.with_name(ckpt_dir.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if ckpt_dir.exists():
        ckpt_dir.rename(old)
    tmp.rename(ckpt_dir)
    shutil.rmtree(old, ignore_errors=True)
    return ckpt_dir


def load_adapter(ckpt_dir: Path, model: nn.Module) -> tuple[int, dict[str, Any]]:
    """Load only the adapter weights of a checkpoint into `model`, for evaluation.

    Contract
    - `model` already has the same adapter attached; its trainable parameters are overwritten.
    - The optimiser and random states are not touched. Returns (step, extra).
    - Missing or incomplete checkpoint -> FileNotFoundError naming what is missing. Different
      parameter names -> ValueError.

    Tests: test_load_adapter
    """
    ckpt_dir = Path(ckpt_dir)
    missing = [f for f in _FILES if not (ckpt_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint {ckpt_dir} is missing or incomplete: {missing}")

    saved = torch.load(ckpt_dir / "adapter.pt", map_location="cpu")
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if saved.keys() != trainable.keys():
        raise ValueError(f"adapter mismatch: checkpoint has {len(saved)} tensors, model has {len(trainable)}")
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(saved[n])
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    return meta["step"], meta["extra"]


def load_checkpoint(
    ckpt_dir: Path, model: nn.Module, optimiser: torch.optim.Optimizer
) -> tuple[int, dict[str, Any]]:
    """Restore a checkpoint written by save_checkpoint into an existing model and optimiser.

    Contract
    - Loads the adapter parameters into `model` (which already has the same adapter
      attached), the optimiser state into `optimiser`, and restores every random state.
    - Returns (step, extra).
    - Training k steps, saving, loading into a fresh model + optimiser and training k more
      gives the same parameters as 2k uninterrupted steps (T3.7).
    - Missing or incomplete checkpoint -> FileNotFoundError naming what is missing.

    Tests: T3.7
    Stuck? Ask the mentor: "stuck load_checkpoint". Resources: KARPATHY-RECIPE
    """
    # MENTOR-WRITTEN (understanding mode)
    ckpt_dir = Path(ckpt_dir)
    step, extra = load_adapter(ckpt_dir, model)
    optimiser.load_state_dict(torch.load(ckpt_dir / "optimiser.pt", map_location="cpu"))
    # rng.pt holds Python/NumPy states (tuples, arrays): our own file, so full unpickling is fine.
    _set_rng_state(torch.load(ckpt_dir / "rng.pt", weights_only=False))
    return step, extra
