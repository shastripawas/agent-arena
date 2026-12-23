"""Batched rollouts: many episodes advance in lockstep so the model generates for all of them at once.

Same turn rules and the same records as `runner.play_episode`; only the scheduling differs. Each
round, every unfinished episode builds its prompt, the replies are generated in batches of
`gen_batch` (left-padded), then every episode applies its reply to its own game.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from fagent.agent.history import History
from fagent.agent.observation import clean_observation
from fagent.agent.parser import parse_command
from fagent.agent.policies import Policy, PolicyOutput
from fagent.agent.prompt import build_prompt
from fagent.envs.textworld_env import StepResult, TextWorldEnv
from fagent.reward.reward import compute_reward, turn_is_invalid
from fagent.rollout.runner import RolloutConfig, episode_id
from fagent.rollout.schema import EpisodeRecord, TurnRecord


@dataclass
class EpisodeState:
    """One episode in progress. `next_prompt` then `advance` plays one turn (play_episode's rules)."""

    env: TextWorldEnv
    cfg: RolloutConfig
    game_seed: int
    rollout: int
    game: StepResult = field(init=False)
    history: History = field(init=False)
    observation: str = field(init=False)
    turns: list[TurnRecord] = field(init=False, default_factory=list)
    done: bool = field(init=False, default=False)
    _pending: tuple = field(init=False, default=())

    def __post_init__(self) -> None:
        # MENTOR-WRITTEN (understanding mode)
        self.game = self.env.reset()
        self.history = History()
        self.observation = self.game.observation

    def _shown(self, text: str) -> str:
        return clean_observation(text) if self.cfg.prompt.clean_observations else text

    def next_prompt(self) -> list[dict[str, str]]:
        """Build this turn's prompt (and remember what the turn record needs)."""
        # MENTOR-WRITTEN (understanding mode)
        history_text, truncated = self.history.render(self.cfg.prompt.history_budget, self.cfg.count_tokens)
        admissible = self.game.info.get("admissible_commands")
        messages = build_prompt(
            self.game.info["objective"], history_text, self._shown(self.observation), admissible, self.cfg.prompt
        )
        self._pending = (messages, truncated, admissible, self.game.score)
        return messages

    def advance(self, out: PolicyOutput) -> bool:
        """Apply the policy's reply to the game, record the turn; returns done."""
        # MENTOR-WRITTEN (understanding mode)
        messages, truncated, admissible, prev_score = self._pending
        cfg, t = self.cfg, len(self.turns)
        command = parse_command(out.text)
        if command is None:  # turn used up, game not stepped
            self.observation = cfg.prompt.invalid_feedback
            self.history.add(cfg.prompt.invalid_command_label, self.observation)
            game_done = False
        else:
            self.game = self.env.step(command)
            self.observation = self.game.observation
            self.history.add(command, self._shown(self.observation))
            game_done = self.game.done
        done = game_done or t == cfg.max_turns - 1
        reward = None
        if cfg.reward is not None:
            invalid = turn_is_invalid(command, admissible, cfg.reward)
            reward = compute_reward(prev_score, self.game.score, self.game.info["max_score"], invalid, cfg.reward)
        self.turns.append(
            TurnRecord(
                episode_id=episode_id(cfg.level, self.game_seed, self.rollout), game_seed=self.game_seed,
                level=cfg.level, rollout=self.rollout, turn=t, prompt=messages, model_output=out.text,
                command=command, valid=command is not None, observation=self.observation, score=self.game.score,
                max_score=self.game.info["max_score"], reward=reward, done=done, history_truncated=truncated,
                action_token_ids=list(out.token_ids), old_logprobs=list(out.logprobs),
            )
        )
        self.done = done
        return done

    def record(self, policy_name: str) -> EpisodeRecord:
        # MENTOR-WRITTEN (understanding mode)
        cfg = self.cfg
        return EpisodeRecord(
            episode_id=episode_id(cfg.level, self.game_seed, self.rollout), game_seed=self.game_seed,
            level=cfg.level, rollout=self.rollout, policy=policy_name, num_turns=len(self.turns),
            invalid_turns=sum(not tr.valid for tr in self.turns), final_score=self.game.score,
            max_score=self.game.info["max_score"], won=bool(self.game.info["won"]), lost=bool(self.game.info["lost"]),
            total_reward=None if cfg.reward is None else sum(tr.reward for tr in self.turns), turns=self.turns,
        )


def _eos_ids(model, tokenizer) -> set[int]:
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    out = set(ids if isinstance(ids, (list, tuple)) else [ids] if ids is not None else [])
    if tokenizer.eos_token_id is not None:
        out.add(tokenizer.eos_token_id)
    return out


def left_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad id lists into (ids [B, T], attention_mask [B, T])."""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, n - len(s):] = 1
    return ids, mask


@torch.no_grad()
def sample_replies(policy, prompts: list[list[dict[str, str]]], gen_batch: int, max_new_tokens: int) -> list[PolicyOutput]:
    """Sample one reply per prompt with an LLMPolicy's model, `gen_batch` prompts per generate call.

    Contract
    - Same sampling as LLMPolicy.act: policy.cfg temperature and top_p, top-k off, at most
      max_new_tokens tokens, gradients off.
    - token_ids: the reply's tokens up to and including the first end-of-sequence token (no prompt,
      no padding). text: decoded token_ids without special tokens.
    - logprobs are left EMPTY: training recomputes old log-probs before the update (keeping raw
      logits for a batch of 64 would cost ~6 GB).
    - Prompts are sorted by length before batching (less padding); outputs come back in input order.

    Tests: test_batched.py (sample_replies_*)
    """
    # MENTOR-WRITTEN (understanding mode)
    model, tok = policy.model, policy.tokenizer
    device = next(model.parameters()).device
    eos = _eos_ids(model, tok)
    encoded = [policy.encode_prompt(m).tolist() for m in prompts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    outputs: list[PolicyOutput | None] = [None] * len(encoded)
    for start in range(0, len(order), gen_batch):
        idx = order[start:start + gen_batch]
        ids, mask = left_pad([encoded[i] for i in idx], tok.pad_token_id)
        seqs = model.generate(
            ids.to(device), attention_mask=mask.to(device), do_sample=True,
            temperature=policy.cfg.temperature, top_p=policy.cfg.top_p, top_k=0,
            max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
        )
        new = seqs[:, ids.shape[1]:].tolist()
        for row, i in enumerate(idx):
            reply = new[row]
            cut = next((k + 1 for k, t in enumerate(reply) if t in eos), len(reply))
            token_ids = reply[:cut]
            outputs[i] = PolicyOutput(text=tok.decode(token_ids, skip_special_tokens=True), token_ids=token_ids)
    return outputs  # type: ignore[return-value]


def play_groups(
    policy: Policy,
    games: list[tuple[int, Path]],
    group_size: int,
    cfg: RolloutConfig,
    max_steps: int,
    gen_batch: int = 64,
    max_new_tokens: int | None = None,
) -> list[list[EpisodeRecord]]:
    """Play group_size rollouts of every game, all episodes in lockstep.

    Contract
    - Returns one list per game (input order) of group_size EpisodeRecords, rollout 0..G-1; records
      follow play_episode's rules exactly (test: same records as play_episode for a deterministic
      policy).
    - An LLMPolicy (anything with .model and .encode_prompt) is sampled in batches of gen_batch
      with max_new_tokens (default: policy.cfg.max_new_tokens). Other policies are asked one
      episode at a time; they must not keep per-episode state (policy.reset() is called once).
    - One TextWorldEnv per episode, all closed before returning (also on error).

    Tests: test_batched.py
    """
    # MENTOR-WRITTEN (understanding mode)
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    is_llm = hasattr(policy, "model") and hasattr(policy, "encode_prompt")
    if is_llm and max_new_tokens is None:
        max_new_tokens = policy.cfg.max_new_tokens
    policy.reset()
    envs: list[TextWorldEnv] = []
    try:
        states: list[EpisodeState] = []
        for seed, path in games:
            for r in range(group_size):
                env = TextWorldEnv(path, max_steps)
                envs.append(env)
                states.append(EpisodeState(env, cfg, seed, r))
        while True:
            active = [s for s in states if not s.done]
            if not active:
                break
            prompts = [s.next_prompt() for s in active]
            if is_llm:
                outs = sample_replies(policy, prompts, gen_batch, max_new_tokens)
            else:
                outs = [policy.act(p, s.game) for p, s in zip(prompts, active)]
            for s, out in zip(active, outs):
                s.advance(out)
        return [
            [states[g * group_size + r].record(policy.name) for r in range(group_size)] for g in range(len(games))
        ]
    finally:
        for env in envs:
            env.close()
