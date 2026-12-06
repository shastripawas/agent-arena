"""Play episodes: the loop that connects game, prompt builder, policy and parser.

This is the loop of project guide §6. Every rollout used for training or evaluation is
produced here, so it records exactly what the policy saw and did.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fagent.agent.history import History, count_words
from fagent.agent.observation import clean_observation
from fagent.agent.parser import parse_command
from fagent.agent.policies import Policy
from fagent.agent.prompt import build_prompt
from fagent.envs.textworld_env import TextWorldEnv
from fagent.reward.reward import compute_reward, turn_is_invalid
from fagent.rollout.schema import EpisodeRecord, TurnRecord
from fagent.utils.config import PromptConfig, RewardConfig


@dataclass(frozen=True)
class RolloutConfig:
    """Settings for playing episodes (built in code from the level and prompt configs)."""

    prompt: PromptConfig
    max_turns: int  # turn cap per episode, counting invalid turns; normally level.max_episode_steps
    level: int  # level number, copied into records
    count_tokens: Callable[[str], int] = count_words  # history size measure
    reward: RewardConfig | None = None  # None: rewards stay None (Phase 1/2 behaviour)


def episode_id(level: int, game_seed: int, rollout: int) -> str:
    """Identifier shared by an episode's turn lines and summary line."""
    return f"L{level}_s{game_seed}_r{rollout}"


def play_episode(
    policy: Policy, env: TextWorldEnv, cfg: RolloutConfig, game_seed: int, rollout: int = 0
) -> EpisodeRecord:
    """Play one full episode and return its record.

    Contract
    - Starts with env.reset(), policy.reset() and an empty History.
    - Each turn: render the history within cfg.prompt.history_budget, build the prompt
      (objective, history, newest observation, admissible commands), ask the policy, parse.
      - Valid command: env.step(command); the game's reply is the turn's observation.
      - No valid command (parse_command gives None): the game is NOT stepped; the turn's
        observation is cfg.prompt.invalid_feedback, the score is unchanged, valid is False.
        It still counts as a turn and the episode continues.
      - History gets (command, observation), with cfg.prompt.invalid_command_label in place
        of the command for an invalid turn.
      - The "newest observation" in the next prompt is this turn's observation.
    - The episode ends when the game says done, or when cfg.max_turns turns (valid or not)
      have been played. The last TurnRecord has done True.
    - Each TurnRecord holds the exact prompt messages, raw output, the policy's token_ids
      and logprobs, history_truncated from render, and the turn's reward (compute_reward with
      turn_is_invalid on the admissible list shown in that turn's prompt), or None when
      cfg.reward is None.
    - The EpisodeRecord: id episode_id(cfg.level, game_seed, rollout), policy = policy.name,
      num_turns, invalid_turns, final_score and max_score, won and lost from the last game
      info, total_reward = sum of the turns' rewards (None when cfg.reward is None).

    Edge cases to handle
    - The first output is invalid (no game step has happened since reset).
    - Every output invalid until the turn cap.
    - The game is won on the very last allowed turn.

    Tests: T1.6, T1.7, test_turn_records_complete
    Stuck? Ask the mentor: "stuck play_episode". Resources: GUIDE-PROJECT, TW-GYM
    """
    # MENTOR-WRITTEN (understanding mode)
    game = env.reset()  # every episode starts from the opening state
    policy.reset()
    history = History()
    objective = game.info["objective"]
    observation = game.observation  # what the next prompt reacts to
    eid = episode_id(cfg.level, game_seed, rollout)
    turns: list[TurnRecord] = []

    def shown(text: str) -> str:
        """What the policy sees: cleaned game text (Phase 3), while records keep the raw text."""
        return clean_observation(text) if cfg.prompt.clean_observations else text

    for t in range(cfg.max_turns):
        history_text, truncated = history.render(cfg.prompt.history_budget, cfg.count_tokens)
        admissible = game.info.get("admissible_commands")  # offered BEFORE this turn's command
        prev_score = game.score
        messages = build_prompt(objective, history_text, shown(observation), admissible, cfg.prompt)
        out = policy.act(messages, game)  # `game` is always the last REAL game step
        command = parse_command(out.text)

        if command is None:
            # Never send None to the game: the turn is used up, the game is not touched.
            observation = cfg.prompt.invalid_feedback
            history.add(cfg.prompt.invalid_command_label, observation)
            game_done = False
        else:
            game = env.step(command)
            observation = game.observation
            history.add(command, shown(observation))
            game_done = game.done

        done = game_done or t == cfg.max_turns - 1  # turn cap counts invalid turns too
        reward = None
        if cfg.reward is not None:  # Phase 3: score gain / max_score, minus c on an invalid turn
            invalid = turn_is_invalid(command, admissible, cfg.reward)
            reward = compute_reward(prev_score, game.score, game.info["max_score"], invalid, cfg.reward)
        turns.append(
            TurnRecord(
                episode_id=eid, game_seed=game_seed, level=cfg.level, rollout=rollout, turn=t,
                prompt=messages, model_output=out.text, command=command, valid=command is not None,
                observation=observation, score=game.score, max_score=game.info["max_score"],
                reward=reward, done=done, history_truncated=truncated,
                action_token_ids=list(out.token_ids), old_logprobs=list(out.logprobs),
            )
        )
        if done:
            break

    return EpisodeRecord(
        episode_id=eid, game_seed=game_seed, level=cfg.level, rollout=rollout, policy=policy.name,
        num_turns=len(turns), invalid_turns=sum(not tr.valid for tr in turns),
        final_score=game.score, max_score=game.info["max_score"],
        won=bool(game.info["won"]), lost=bool(game.info["lost"]),
        total_reward=None if cfg.reward is None else sum(tr.reward for tr in turns),
        turns=turns,
    )


def play_group(
    policy: Policy, game: Path, group_size: int, cfg: RolloutConfig, game_seed: int, max_steps: int
) -> list[EpisodeRecord]:
    """Play the same game group_size times (the G rollouts of GRPO).

    Contract
    - Returns group_size EpisodeRecords with rollout = 0, 1, ..., group_size - 1.
    - Every rollout starts from the game's opening state; no state leaks between rollouts.
    - The environment is created with max_steps and closed before returning, also on error.
    - The policy is not re-seeded between rollouts, so a stochastic policy gives different
      rollouts.

    Edge cases to handle
    - group_size 1.
    - group_size < 1 -> ValueError.

    Tests: test_group_rollouts_differ, test_group_indices
    Stuck? Ask the mentor: "stuck play_group". Resources: GRPO-TRL
    """
    # MENTOR-WRITTEN (understanding mode)
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    env = TextWorldEnv(game, max_steps)
    try:
        # One env, reset at the start of every play_episode: independent rollouts. The policy
        # is not re-seeded, so a random policy continues its stream: different rollouts.
        return [play_episode(policy, env, cfg, game_seed, rollout=r) for r in range(group_size)]
    finally:
        env.close()
