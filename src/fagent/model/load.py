"""Load the frozen base model and tokenizer, and attach a trainable LoRA adapter.

Only the adapter is ever trained, so "base frozen, adapter trainable, adapter starts as a
no-op" are the three properties every later phase relies on.
"""

from __future__ import annotations

import torch  # noqa: F401
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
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

    modelid= cfg.model_id
    tokenizer = AutoTokenizer.from_pretrained(modelid)

    # MENTOR-WRITTEN (understanding mode): device, dtype check, 4-bit, eval mode.
    # One device: "auto" means CUDA if available, else CPU (never split the model across devices).
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, cfg.dtype)
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(
            f"{torch.cuda.get_device_name()} has no native bfloat16 (e.g. a T4): set dtype: float16 in configs/model.yaml"
        )
    kwargs = {}
    if cfg.load_in_4bit:
        if device != "cuda":
            raise RuntimeError("load_in_4bit needs a CUDA GPU (bitsandbytes)")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
    model = AutoModelForCausalLM.from_pretrained(modelid, device_map=device, dtype=dtype, **kwargs)
    model.eval()
    model.requires_grad_(False)
    tokenizer.padding_side = 'left'
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer
    #sraise NotImplementedError("Phase 2: load_model_and_tokenizer")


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
    if cfg.lora_targets is None:  # corrected by mentor (understanding mode): `is None`
        raise ValueError("No target values selected")
    peft_config = LoraConfig(target_modules=cfg.lora_targets, inference_mode=False, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout)
    peft_model = get_peft_model(model, peft_config)
    peft_model.eval()  # MENTOR-WRITTEN (understanding mode): get_peft_model switches to training mode
    return peft_model
    #raise NotImplementedError("Phase 2: attach_lora")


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

    #trainable, total = model.get_nb_trainable_parameters()
    #return {"trainable": trainable, "total": total, "percent": (trainable/total)*100}
    #return {"trainable": 0, "total": model.num_parameters(), "percent": 0.0}
    tot_pars = 0
    tr_params = 0
    for p in model.parameters():
        temp = p.numel()  # corrected by mentor (understanding mode): works for any shape, scalar () gives 1
        if p.requires_grad:
            tr_params+=temp
        tot_pars+=temp

    percent = 100.0 * tr_params / tot_pars if tot_pars else 0.0  # corrected by mentor: no division by zero
    return {"trainable": tr_params, "total": tot_pars, "percent": percent}

    #raise NotImplementedError("Phase 2: trainable_report")
