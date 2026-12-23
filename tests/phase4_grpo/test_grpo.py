"""T4.7–T4.9 and the training-loop helpers, on the tiny CPU model."""

import json
from dataclasses import replace

import pytest
import torch

from fagent.model.logprobs import action_logprobs
from fagent.rollout.schema import EpisodeRecord, TurnRecord
from fagent.train.advantages import episode_advantages
from fagent.train.grpo import (
    TurnItem, episodes_to_items, games_for_batch, pack_micro_batches, penalised_turns, score_items, update,
)
from fagent.utils.config import load_train


def tcfg(**kw):
    return replace(load_train(), **{"micro_batch_tokens": 10_000, "minibatches": 1, "epochs": 1, **kw})


def _items(tok, specs):
    """specs: (prompt words, reply words, advantage, group)."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    return [TurnItem(enc(p), enc(a), adv, g) for p, a, adv, g in specs]


SPECS = [
    ("go north", "COMMAND: take key", 1.0, 0),
    ("open the door with the key . You are in room", "COMMAND: go", -0.5, 0),
    ("look", "COMMAND: open the chest from the safe", 0.3, 1),
    ("inventory ! ?", "w1 w2 w3 COMMAND: west", -1.2, 1),
]


@pytest.mark.cpu
def test_score_items_matches_action_logprobs(lora_setup):
    """One left-padded pass gives the same per-token log-probs as action_logprobs per item."""
    model, tok, _ = lora_setup
    items = _items(tok, SPECS)
    logp, mask = score_items(model, items, tok.pad_token_id)
    assert logp.shape == mask.shape == (4, max(len(it.action_ids) for it in items))
    for k, it in enumerate(items):
        ref = action_logprobs(model, torch.tensor(it.prompt_ids), torch.tensor(it.action_ids))
        assert mask[k].sum().item() == len(it.action_ids)
        assert logp[k, mask[k]].tolist() == pytest.approx(ref.tolist(), abs=1e-5)


@pytest.mark.cpu
def test_score_items_differentiable(lora_setup):
    model, tok, _ = lora_setup
    logp, mask = score_items(model, _items(tok, SPECS[:2]), tok.pad_token_id)
    (logp * mask).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)


@pytest.mark.cpu
def test_pack_micro_batches():
    items = [TurnItem([0] * n, [1], 0.0, 0) for n in (9, 1, 4, 4, 2, 30)]  # lengths 10, 2, 5, 5, 3, 31
    batches = pack_micro_batches(items, max_tokens=12)
    assert sorted(i for b in batches for i in b) == list(range(6))
    for b in batches:
        longest = max(items[i].length for i in b)
        assert len(b) * longest <= 12 or len(b) == 1
    # sorted by length: [2, 3] (2x3=6), then 5, 5 would make 3x5=15 > 12 -> new batch [5, 5], [10], [31]
    assert [[items[i].length for i in b] for b in batches] == [[2, 3], [5, 5], [10], [31]]


def _episode(seed, rollout, total, n_turns, empty_turn=False):
    turns = [
        TurnRecord(
            episode_id=f"e{seed}_{rollout}", game_seed=seed, level=1, rollout=rollout, turn=t,
            prompt=[{"role": "user", "content": f"go north {t}"}], model_output="x", command=None, valid=False,
            observation="o", score=0, max_score=1, reward=0.0, done=t == n_turns - 1, history_truncated=False,
            action_token_ids=[] if (empty_turn and t == 0) else [5, 6], old_logprobs=[],
        )
        for t in range(n_turns)
    ]
    return EpisodeRecord(f"e{seed}_{rollout}", seed, 1, rollout, "llm", n_turns, n_turns, 0, 1, False, False, total, turns)


@pytest.mark.cpu
def test_episodes_to_items():
    """Group 0: returns [1, 0] -> A = [+1, -1]; 3 + 2 turns, one with no tokens -> 4 items.
    Group 1: returns equal -> zero advantages, no items."""
    groups = [
        [_episode(1, 0, 1.0, 3, empty_turn=True), _episode(1, 1, 0.0, 2)],
        [_episode(2, 0, 0.5, 2), _episode(2, 1, 0.5, 2)],
    ]
    items, advs = episodes_to_items(groups, 0.1, encode=lambda m: [len(m[0]["content"])])
    assert advs == [pytest.approx([1.0, -1.0]), [0.0, 0.0]]
    assert [it.adv for it in items] == pytest.approx([1.0, 1.0, -1.0, -1.0])
    assert all(it.group == 0 and it.action_ids == [5, 6] for it in items)


@pytest.mark.cpu
def test_penalised_turns():
    """No-command and off-list turns are listed with their reason; valid turns, scoring or not, are not."""
    from fagent.reward.reward import compute_reward
    from fagent.utils.config import RewardConfig

    cfg = RewardConfig(invalid_penalty=0.02, penalise_offlist=True)
    ep = _episode(1, 0, 1.0, 5)
    # (command, cumulative score, invalid); max_score 2
    plan = [("look", 0, False), (None, 0, True), ("fly", 0, True), ("take key", 1, False), ("Open  it", 2, True)]
    ep.turns = [
        replace(t, command=c, score=s, max_score=2, reward=compute_reward(prev, s, 2, inv, cfg))
        for t, (c, s, inv), prev in zip(ep.turns, plan, [0, 0, 0, 0, 1])
    ]
    rows = penalised_turns([ep], cfg.invalid_penalty)
    assert [(r["turn"], r["reason"], r["command"]) for r in rows] == [
        (1, "no_command", None), (2, "offlist", "fly"), (4, "offlist", "Open  it")
    ]
    assert rows[0] | {"turn": 0} == {
        "game_seed": 1, "rollout": 0, "turn": 0, "reason": "no_command", "command": None,
        "model_output": "x", "n_tokens": 2,
    }


@pytest.mark.cpu
def test_games_for_batch():
    games = [(s, f"g{s}") for s in range(20)]
    a = games_for_batch(games, 8, seed=0, batch=3)
    assert a == games_for_batch(games, 8, seed=0, batch=3)  # pure function of (seed, batch)
    assert len(set(a)) == 8
    assert a != games_for_batch(games, 8, seed=0, batch=4)
    with pytest.raises(ValueError):
        games_for_batch(games, 21, seed=0, batch=1)


@pytest.mark.cpu
def test_only_lora_updates(lora_setup):
    """T4.7: after one optimiser step, base weights are bit-identical and adapter weights changed."""
    model, tok, _ = lora_setup
    base = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    adapter = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert base and adapter and all("lora_" in n for n in adapter)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    out = update(model, opt, _items(tok, SPECS), tcfg(), tok.pad_token_id)
    assert out["n_updates"] == 1
    for n, p in model.named_parameters():
        if n in base:
            assert torch.equal(p, base[n]), n
    assert any(not torch.equal(p, adapter[n]) for n, p in model.named_parameters() if n in adapter)


@pytest.mark.cpu
def test_update_ratios(lora_setup):
    """First minibatch: ratio exactly 1 (θ_old = current weights). With 2 minibatches the second is
    scored after one step, so its ratios move away from 1."""
    model, tok, _ = lora_setup
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    out = update(model, opt, _items(tok, SPECS), tcfg(minibatches=2), tok.pad_token_id)
    assert out["n_updates"] == 2
    assert out["first_ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert out["ratio_max"] > 1.0 + 1e-4 or out["last_clip_frac"] > 0 or abs(out["ratio_mean"] - 1) > 1e-6


@pytest.mark.cpu
def test_update_no_items(lora_setup):
    model, tok, _ = lora_setup
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    assert update(model, opt, [], tcfg(), tok.pad_token_id)["n_updates"] == 0


@pytest.mark.cpu
def test_bandit_learns(tiny_cfg):
    """T4.8: one prompt, two possible one-token outputs; the rewarded one ("south", reward 1; "north" 0)
    starts as the LESS likely of the two. Sample G = 8 from the model's two-way distribution, group
    advantages, one update per round. p(south | north or south) must rise above 0.9.

    The tiny model's frozen lm_head is scaled x5 first: with its init (std 0.02) and the final RMSNorm,
    the largest reachable logit gap between two tokens is ~0.9, i.e. a two-way probability of ~0.71,
    so 0.9 would be impossible whatever the training loop does."""
    from fagent.model.load import attach_lora, load_model_and_tokenizer

    model, tok = load_model_and_tokenizer(tiny_cfg)
    with torch.no_grad():
        model.lm_head.weight.mul_(5)
    model = attach_lora(model, tiny_cfg)
    bad, good = tok.convert_tokens_to_ids(["north", "south"])  # good = "south" is rewarded
    prompt = tok("go", add_special_tokens=False).input_ids
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
    gen = torch.Generator().manual_seed(0)

    def p_good():
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([prompt])).logits[0, -1, [good, bad]]
        return torch.softmax(logits, -1)[0].item()

    start = p_good()
    assert start < 0.5, start  # the rewarded output starts as the less likely one
    for _ in range(200):
        picks = torch.bernoulli(torch.full((8,), p_good()), generator=gen).bool().tolist()
        rewards = [1.0 if pk else 0.0 for pk in picks]
        adv = episode_advantages(rewards, std_floor=0.1).tolist()
        items = [TurnItem(prompt, [good if pk else bad], a, 0) for pk, a in zip(picks, adv) if a != 0.0]
        update(model, opt, items, tcfg(), tok.pad_token_id)
        if p_good() > 0.95:
            break
    assert p_good() > 0.9, f"p(south) {start:.3f} -> {p_good():.3f}"
