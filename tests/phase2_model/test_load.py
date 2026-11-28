"""T2.1, T2.2: base frozen, adapter trainable, adapter is a no-op at init."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from fagent.model.load import attach_lora, load_model_and_tokenizer, trainable_report  # noqa: E402

pytestmark = pytest.mark.cpu

# Hand-computed LoRA size for the tiny model with r = 4 on q_proj and v_proj, 2 layers:
#   q_proj 32 -> 32: A is 4 x 32 = 128, B is 32 x 4 = 128  -> 256
#   v_proj 32 -> 16: A is 4 x 32 = 128, B is 16 x 4 =  64  -> 192
#   per layer 448, two layers -> 896
TINY_LORA_PARAMS = 896


def test_load_tiny(tiny_cfg):
    model, tok = load_model_and_tokenizer(tiny_cfg)
    assert all(not p.requires_grad for p in model.parameters()), "base must be frozen"
    assert not model.training, "model must be in eval mode"
    assert tok.pad_token is not None
    assert tok.padding_side == "left"
    assert next(model.parameters()).dtype == torch.float32


def test_trainable_report_counts(tiny_cfg):
    model, _ = load_model_and_tokenizer(tiny_cfg)
    r = trainable_report(model)
    assert r == {"trainable": 0, "total": model.num_parameters(), "percent": 0.0}


def test_base_frozen(tiny_cfg):
    """T2.1 (tiny): only adapter parameters are trainable, and there are exactly 896 of them."""
    model, _ = load_model_and_tokenizer(tiny_cfg)
    base_total = model.num_parameters()
    model = attach_lora(model, tiny_cfg)
    for name, p in model.named_parameters():
        assert p.requires_grad == ("lora_" in name), f"{name}: requires_grad={p.requires_grad}"
    r = trainable_report(model)
    assert r["trainable"] == TINY_LORA_PARAMS
    assert r["total"] == base_total + TINY_LORA_PARAMS
    assert r["percent"] == pytest.approx(100 * TINY_LORA_PARAMS / (base_total + TINY_LORA_PARAMS))


def test_attach_requires_targets(tiny_cfg):
    model, _ = load_model_and_tokenizer(tiny_cfg)
    with pytest.raises(ValueError):
        attach_lora(model, replace(tiny_cfg, lora_targets=None))
    model, _ = load_model_and_tokenizer(tiny_cfg)
    with pytest.raises(ValueError):
        attach_lora(model, replace(tiny_cfg, lora_targets=("no_such_module",)))


def test_adapter_is_identity_at_init(tiny_cfg):
    """T2.2: with a fresh adapter, logits equal the base model's logits."""
    model, tok = load_model_and_tokenizer(tiny_cfg)
    ids = torch.tensor([tok("Goal: open the fridge . Now: You are in room .").input_ids])
    with torch.no_grad():
        base_logits = model(ids).logits.clone()
    model = attach_lora(model, tiny_cfg)
    with torch.no_grad():
        lora_logits = model(ids).logits
    assert torch.allclose(base_logits, lora_logits, atol=1e-6)


@pytest.mark.gpu
def test_base_frozen_real_model():
    """T2.1 (real model): trainable share below 2% with the configured adapter."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from fagent.utils.config import load_model_config

    cfg = load_model_config()
    if cfg.lora_targets is None:
        pytest.skip("set lora_targets in configs/model.yaml first")
    model, _ = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    r = trainable_report(model)
    print(f"\ntrainable {r['trainable']:,} of {r['total']:,} ({r['percent']:.3f}%)")
    assert 0 < r["percent"] < 2.0
    for name, p in model.named_parameters():
        assert p.requires_grad == ("lora_" in name), name
