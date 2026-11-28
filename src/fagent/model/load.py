"""Load the frozen base model and tokenizer, and attach a trainable LoRA adapter.

Only the adapter is ever trained, so "base frozen, adapter trainable, adapter starts as a
no-op" are the three properties every later phase relies on.
"""

from __future__ import annotations

import torch  # noqa: F401
from torch import nn

from fagent.utils.config import ModelConfig


def load_model_and_tokenizer(cfg: ModelConfig) -> tuple[nn.Module, "PreTrainedTokenizerBase"]:  # noqa: F821
    """Load the base causal language model and its tokenizer.

    Contract
    - Loads `cfg.model_id` (a Hub id or a local directory) in `cfg.dtype`; in 4-bit when
      `cfg.load_in_4bit` is true.
    - Places it on `cfg.device` ("auto" = CUDA if available, else CPU).
    - Every parameter of the returned model has requires_grad False.
    - The model is in eval mode.
    - The tokenizer has a pad token (if the tokenizer defines none, use its end-of-sequence
      token) and pads on the left (needed for batched generation).

    Inputs / outputs
    - cfg: model settings (configs/model.yaml).
    - returns: (model, tokenizer).

    Edge cases to handle
    - A tokenizer with no pad token.
    - dtype "float32" on CPU (the tiny test model).
    - bfloat16 requested on a GPU that does not support it (fail clearly, do not silently
      fall back).

    Tests: T2.1, test_load_tiny
    Stuck? Ask the mentor: "stuck load_model_and_tokenizer". Resources: HF-PEFT-QUANT, UNSLOTH-QWEN35
    """
    raise NotImplementedError("Phase 2: load_model_and_tokenizer")


def attach_lora(model: nn.Module, cfg: ModelConfig) -> nn.Module:
    """Add a LoRA adapter to a loaded base model.

    Contract
    - Uses rank cfg.lora_r, alpha cfg.lora_alpha, dropout cfg.lora_dropout, on the modules
      named by cfg.lora_targets (module-name suffixes, or "all-linear").
    - Raises ValueError if cfg.lora_targets is None (targets must be chosen from the printed
      module names first).
    - Afterwards, exactly the adapter's parameters have requires_grad True; every base
      parameter stays frozen.
    - A freshly attached adapter does not change the model's outputs at all.

    Inputs / outputs
    - model: from load_model_and_tokenizer.
    - cfg: model settings.
    - returns: the model with the adapter attached.

    Edge cases to handle
    - lora_targets None.
    - A target name that matches no module (fail, do not attach an empty adapter).

    Tests: T2.1, T2.2
    Stuck? Ask the mentor: "stuck attach_lora".
    Resources: LORA-PAPER, LORA-SCRATCH, HF-PEFT-CONCEPT, HF-PEFT-LORA
    """
    raise NotImplementedError("Phase 2: attach_lora")


def trainable_report(model: nn.Module) -> dict[str, int | float]:
    """Count trainable and total parameters.

    Contract
    - Returns {"trainable": int, "total": int, "percent": float} where percent is
      100 * trainable / total.
    - Counts parameters only (not buffers), each shared parameter once.

    Edge cases to handle
    - A model with nothing trainable (percent 0.0).

    Tests: T2.1, test_trainable_report_counts
    Stuck? Ask the mentor: "stuck trainable_report". Resources: LORA-SCRATCH
    """
    raise NotImplementedError("Phase 2: trainable_report")
