"""Tiny random model + tokenizer for CPU tests (no download).

Architecture: Granite (a Llama-style decoder), 2 layers, hidden 32, 4 query heads, 2 key/value
heads (head dim 8). Granite rather than Qwen2 because transformers 5 loads any `qwen2` directory
with Qwen2Tokenizer, which mangles this word-level test tokenizer; Granite falls back to the
generic tokenizer saved in tokenizer.json.
So q_proj maps 32 -> 32 and v_proj maps 32 -> 16, which the LoRA parameter counts in
test_load.py are computed from by hand.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fagent.utils.config import ModelConfig


def _require_ml():
    """Skip (not fail) when the Phase 2 packages are not installed."""
    for name in ("torch", "transformers", "peft"):
        pytest.importorskip(name)

SPECIAL = ["<unk>", "<|im_start|>", "<|im_end|>", "<eos>"]
WORDS = (
    "system user assistant COMMAND: go north south east west take open close look inventory "
    "unlock lock with from the a key door chest fridge safe box Goal: Now: Valid commands: "
    "What has happened so far: You are in room . , ! ? > ( ) no command"
).split()
FILLER = [f"w{i}" for i in range(200)]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _build_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIAL + sorted(set(WORDS)) + FILLER)}
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="<unk>", eos_token="<eos>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    tok.chat_template = CHAT_TEMPLATE
    # Deliberately no pad token: load_model_and_tokenizer must add one.
    return tok


def _build_model(vocab_size: int, eos_id: int):
    import torch
    from transformers import GraniteConfig, GraniteForCausalLM

    torch.manual_seed(0)
    cfg = GraniteConfig(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        tie_word_embeddings=False, eos_token_id=eos_id, bos_token_id=None, pad_token_id=None,
    )
    return GraniteForCausalLM(cfg)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> Path:
    _require_ml()
    d = tmp_path_factory.mktemp("tiny_model")
    tok = _build_tokenizer()
    model = _build_model(len(tok), tok.eos_token_id)
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return d


@pytest.fixture
def tiny_cfg(tiny_dir) -> ModelConfig:
    return ModelConfig(
        model_id=str(tiny_dir), dtype="float32", load_in_4bit=False, device="cpu",
        lora_r=4, lora_alpha=8, lora_dropout=0.0, lora_targets=("q_proj", "v_proj"),
        temperature=1.0, top_p=1.0, max_new_tokens=12, enable_thinking=False,
        group_size=2, seed=0,
    )


def randomise_adapter(model, std: float = 0.1, seed: int = 1) -> None:
    """Give the adapter non-zero weights so it actually changes outputs (tests only)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * std)


__all__ = ["randomise_adapter", "replace"]
