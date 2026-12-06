"""T3.7: save + resume reproduces uninterrupted training exactly (tiny model, CPU).

Each training step draws its batch from torch's global random generator and uses dropout, so a
resume that forgets RNG state or optimiser state gives different parameters.
"""

from dataclasses import replace

import pytest

from fagent.train.checkpoint import load_checkpoint, save_checkpoint


def _setup(tiny_cfg):
    import torch

    from fagent.model.load import attach_lora, load_model_and_tokenizer

    cfg = replace(tiny_cfg, lora_dropout=0.1)  # randomness inside the forward pass too
    model, tok = load_model_and_tokenizer(cfg)
    model = attach_lora(model, cfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    return model, opt, len(tok)


def _train(model, opt, vocab, steps):
    import torch

    for _ in range(steps):
        ids = torch.randint(0, vocab, (2, 8))  # batch drawn from the global RNG
        loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad()
        loss.backward()
        opt.step()


def _adapter(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.cpu
def test_checkpoint_resume(tiny_cfg, tmp_path):
    import torch

    k = 3
    # Uninterrupted: 2k steps.
    torch.manual_seed(123)
    model_a, opt_a, vocab = _setup(tiny_cfg)
    torch.manual_seed(7)
    _train(model_a, opt_a, vocab, 2 * k)
    expected = _adapter(model_a)

    # Interrupted: k steps, save, throw everything away, fresh model, load, k steps.
    torch.manual_seed(123)
    model_b, opt_b, vocab = _setup(tiny_cfg)
    torch.manual_seed(7)
    _train(model_b, opt_b, vocab, k)
    save_checkpoint(tmp_path / "ckpt", model_b, opt_b, step=k, extra={"level": 1})
    del model_b, opt_b
    torch.manual_seed(999)  # the RNG must come from the checkpoint, not from here
    model_c, opt_c, vocab = _setup(tiny_cfg)
    step, extra = load_checkpoint(tmp_path / "ckpt", model_c, opt_c)
    assert step == k and extra == {"level": 1}
    _train(model_c, opt_c, vocab, k)

    got = _adapter(model_c)
    assert got.keys() == expected.keys()
    for name in expected:
        assert torch.equal(got[name], expected[name]), name


@pytest.mark.cpu
def test_checkpoint_adapter_only(tiny_cfg, tmp_path):
    """The checkpoint is smaller than the frozen base weights: base parameters are not saved."""
    model, opt, vocab = _setup(tiny_cfg)
    _train(model, opt, vocab, 1)
    d = save_checkpoint(tmp_path / "ckpt", model, opt, step=1)
    saved_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if not p.requires_grad)
    adapter_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    assert saved_bytes < base_bytes
    assert saved_bytes > adapter_bytes  # adapter weights (+ optimiser moments) are in there


@pytest.mark.cpu
def test_load_missing_checkpoint(tiny_cfg, tmp_path):
    model, opt, _ = _setup(tiny_cfg)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nothing_here", model, opt)
