"""T2.3, T2.4, T2.5: log-probabilities and generation on the tiny model."""

import pytest

torch = pytest.importorskip("torch")

from fagent.agent.llm_policy import LLMPolicy  # noqa: E402
from fagent.agent.prompt import build_prompt  # noqa: E402
from fagent.envs.textworld_env import StepResult  # noqa: E402
from fagent.model.load import attach_lora, load_model_and_tokenizer  # noqa: E402
from fagent.model.logprobs import action_logprobs, transcript_logprobs  # noqa: E402
from fagent.utils.config import load_prompt  # noqa: E402

from .conftest import randomise_adapter, replace  # noqa: E402

pytestmark = pytest.mark.cpu

DUMMY_STEP = StepResult(observation="", score=0, done=False, info={})


@pytest.fixture
def lora_model(tiny_cfg):
    model, tok = load_model_and_tokenizer(tiny_cfg)
    model = attach_lora(model, tiny_cfg)
    randomise_adapter(model)  # adapter now changes outputs, so it is part of what is checked
    return model, tok


def _messages(i=0):
    goal = ["open the fridge", "take the key from the chest", "go east"][i % 3]
    return build_prompt(goal, "> look\nYou are in room .", "You are in room . no command", ["look", "go east"], load_prompt())


def test_logprob_consistency(lora_model, tiny_cfg):
    """T2.3: log-probs captured at sampling equal those recomputed by teacher forcing (1e-3)."""
    model, tok = lora_model
    for i, seed in enumerate((0, 1, 2)):
        policy = LLMPolicy(model, tok, replace(tiny_cfg, seed=seed))
        messages = _messages(i)
        out = policy.act(messages, DUMMY_STEP)
        assert len(out.token_ids) == len(out.logprobs) >= 1
        recomputed = action_logprobs(model, policy.encode_prompt(messages), torch.tensor(out.token_ids))
        captured = torch.tensor(out.logprobs, dtype=recomputed.dtype)
        assert torch.allclose(recomputed.detach(), captured, atol=1e-3), (
            f"max difference {float((recomputed.detach() - captured).abs().max()):.2e}"
        )


def test_llm_policy_output_consistent(lora_model, tiny_cfg):
    model, tok = lora_model
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    grads_flag = {n: p.requires_grad for n, p in model.named_parameters()}
    policy = LLMPolicy(model, tok, tiny_cfg)
    out = policy.act(_messages(), DUMMY_STEP)
    assert out.text == tok.decode(out.token_ids, skip_special_tokens=True)
    assert all(lp <= 0.0 for lp in out.logprobs)
    assert all(isinstance(t, int) for t in out.token_ids)
    assert all(isinstance(lp, float) for lp in out.logprobs)
    assert not model.training
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]) and p.requires_grad == grads_flag[n], f"{n} changed"
    # Same seed, same messages -> same output.
    again = LLMPolicy(model, tok, tiny_cfg).act(_messages(), DUMMY_STEP)
    assert again.token_ids == out.token_ids


def test_encode_prompt(lora_model, tiny_cfg):
    model, tok = lora_model
    policy = LLMPolicy(model, tok, tiny_cfg)
    ids = policy.encode_prompt(_messages())
    assert ids.dim() == 1 and ids.dtype == torch.long
    assert torch.equal(ids, policy.encode_prompt(_messages()))
    text = tok.decode(ids)
    assert text.rstrip().endswith("<|im_start|> assistant"), "generation prompt missing"


def test_generation_cap(lora_model, tiny_cfg):
    """T2.5: no turn exceeds the configured new-token cap."""
    model, tok = lora_model
    cfg = replace(tiny_cfg, max_new_tokens=5)
    for seed in range(5):
        out = LLMPolicy(model, tok, replace(cfg, seed=seed)).act(_messages(seed), DUMMY_STEP)
        assert 1 <= len(out.token_ids) <= 5


def test_action_logprobs_shape_and_grad(lora_model):
    model, tok = lora_model
    prompt = torch.tensor(tok("Goal: open the fridge . Now:").input_ids)
    action = torch.tensor(tok("COMMAND: open the fridge").input_ids)
    lp = action_logprobs(model, prompt, action)
    assert lp.shape == (len(action),)
    assert bool((lp <= 0).all())
    lp.sum().backward()
    lora_grads = [p.grad for n, p in model.named_parameters() if "lora_" in n]
    assert any(g is not None and g.abs().sum() > 0 for g in lora_grads), "no gradient reached the adapter"
    assert all(p.grad is None for n, p in model.named_parameters() if "lora_" not in n)


def test_action_logprobs_causal(lora_model):
    """A token's score depends on the prompt and earlier action tokens only, never later ones."""
    model, tok = lora_model
    prompt = torch.tensor(tok("Goal: go east . Now: You are in room .").input_ids)
    action = torch.tensor(tok("COMMAND: go east").input_ids)
    with torch.no_grad():
        full = action_logprobs(model, prompt, action)
        first_two = action_logprobs(model, prompt, action[:2])
        single = action_logprobs(model, prompt, action[:1])
        other_prompt = action_logprobs(model, torch.tensor(tok("Goal: take the key").input_ids), action)
    assert torch.allclose(full[:2], first_two, atol=1e-5)
    assert single.shape == (1,) and torch.allclose(full[:1], single, atol=1e-5)
    assert not torch.allclose(full, other_prompt), "scores ignore the prompt"


def test_single_pass_equals_per_turn(lora_model):
    """T2.4: one forward pass over a transcript gives the same per-span log-probs as separate passes."""
    model, _ = lora_model
    g = torch.Generator().manual_seed(0)
    full = torch.randint(4, 200, (40,), generator=g)
    spans = [(5, 9), (12, 20), (20, 23), (35, 40)]  # includes adjacent spans and one at the end

    calls = []
    handle = model.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        got = transcript_logprobs(model, full, spans)
    handle.remove()
    assert len(calls) == 1, f"expected one forward pass, saw {len(calls)}"

    assert len(got) == len(spans)
    with torch.no_grad():
        for (s, e), lp in zip(spans, got):
            want = action_logprobs(model, full[:s], full[s:e])
            assert lp.shape == (e - s,)
            assert torch.allclose(lp, want, atol=1e-4), f"span {(s, e)} differs"


@pytest.mark.parametrize("spans", [[(0, 3)], [(5, 50)], [(7, 7)], [(3, 8), (6, 10)], [(10, 12), (4, 6)]])
def test_transcript_bad_spans(lora_model, spans):
    model, _ = lora_model
    with pytest.raises(ValueError):
        transcript_logprobs(model, torch.arange(4, 44), spans)


def test_action_logprobs_one_token_distribution(lora_model):
    """Scoring every possible one-token action must give a probability distribution.

    Under the correct computation all candidates are scored from the SAME prediction (the one
    made at the last prompt position), so exp(score) over the whole vocabulary sums to 1.
    If a candidate's score could see the candidate itself, the candidates are scored from
    different predictions and the sum is not 1.
    """
    model, tok = lora_model
    prompt = torch.tensor(tok("Goal: open the fridge . Now:").input_ids)
    vocab = model.get_output_embeddings().weight.shape[0]
    with torch.no_grad():
        scores = torch.stack([action_logprobs(model, prompt, torch.tensor([t]))[0] for t in range(vocab)])
    assert float(scores.exp().sum()) == pytest.approx(1.0, abs=1e-4)


def test_action_logprobs_finite_for_unlikely_tokens(lora_model):
    """A very unlikely token still gets a finite (very negative) log-probability, not -inf.

    The output layer is scaled up so the least likely token's probability is below the
    smallest positive float32 (about 1e-45): its probability rounds to 0, its log-probability
    does not.
    """
    model, tok = lora_model
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(500.0)
    prompt = torch.tensor(tok("Goal: open the fridge . Now:").input_ids)
    with torch.no_grad():
        last = model(prompt[None]).logits[0, -1]
        worst = int(last.argmin())
        assert float(last.max() - last.min()) > 150, "test setup: logit gap too small to underflow"
        lp = action_logprobs(model, prompt, torch.tensor([worst]))
    assert torch.isfinite(lp).all() and float(lp[0]) < -150
