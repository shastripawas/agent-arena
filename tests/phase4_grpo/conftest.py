"""Phase 4 fixtures: the tiny CPU model from Phase 2, wrapped with a fresh LoRA adapter."""

import pytest

from tests.phase2_model.conftest import randomise_adapter, tiny_cfg, tiny_dir  # noqa: F401  (pytest fixtures)


@pytest.fixture
def lora_setup(tiny_cfg):
    """(model, tokenizer, LLMPolicy) on CPU; the adapter is given non-zero weights."""
    from fagent.agent.llm_policy import LLMPolicy
    from fagent.model.load import attach_lora, load_model_and_tokenizer

    model, tok = load_model_and_tokenizer(tiny_cfg)
    model = attach_lora(model, tiny_cfg)
    randomise_adapter(model)
    return model, tok, LLMPolicy(model, tok, tiny_cfg)
