"""Policies: anything that turns a prompt into raw output text.

Phase 1 policies need no GPU and ignore the prompt; LLMPolicy (Phase 2) reads it. All of
them return text that goes through the same parser, so the loop cannot tell them apart.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from fagent.envs.textworld_env import StepResult


@dataclass
class PolicyOutput:
    """One policy decision."""

    text: str  # raw output; must contain the COMMAND: line to be valid
    token_ids: list[int] = field(default_factory=list)  # generated token ids (LLM only)
    logprobs: list[float] = field(default_factory=list)  # their log-probabilities (LLM only)


class Policy:
    """Base class. Subclasses implement act(); reset() is called at the start of every episode."""

    name: str = "policy"

    def reset(self) -> None:
        """Forget anything about the previous episode. Default: nothing to forget."""

    def act(self, messages: list[dict[str, str]], step: StepResult) -> PolicyOutput:
        """Decide the next output.

        - messages: the prompt from build_prompt.
        - step: the latest StepResult from the game (its info carries admissible and policy
          commands). After a turn with no valid command it is still the last real game step.
        """
        raise NotImplementedError


class RandomPolicy(Policy):
    """Picks uniformly among the currently valid commands."""

    name = "random"

    def __init__(self, seed: int) -> None:
        """Contract: all randomness comes from this seed; two policies with the same seed,
        playing the same game, make the same choices.

        Tests: T1.6 (group), test_random_policy_seeded
        Stuck? Ask the mentor: "stuck RandomPolicy". Resources: TW-GYM
        """
        # MENTOR-WRITTEN (understanding mode)
        self._rng = random.Random(seed)  # own generator: independent of global random state

    def act(self, messages: list[dict[str, str]], step: StepResult) -> PolicyOutput:
        """Contract
        - Chooses one command uniformly at random from step.info["admissible_commands"].
        - Returns PolicyOutput whose text parses (parse_command) to exactly that command;
          token_ids and logprobs empty.
        - Successive calls continue the same random stream (not restarted per episode), so
          the rollouts of a group differ.

        Edge cases to handle
        - An empty admissible list: return "COMMAND: look".

        Tests: test_random_policy_valid, test_random_policy_seeded, test_group_rollouts_differ
        Stuck? Ask the mentor: "stuck RandomPolicy". Resources: TW-GYM
        """
        # MENTOR-WRITTEN (understanding mode)
        commands = step.info.get("admissible_commands") or []
        command = self._rng.choice(commands) if commands else "look"
        return PolicyOutput(text=f"COMMAND: {command}")


class WalkthroughPolicy(Policy):
    """Plays the game's own solution."""

    name = "walkthrough"

    def act(self, messages: list[dict[str, str]], step: StepResult) -> PolicyOutput:
        """Contract
        - Returns a PolicyOutput whose text parses to the next command of a winning plan.
        - Wins every game whose walkthrough works, including when some earlier turn was
          wasted (an invalid output, or a command that changed nothing).
        - token_ids and logprobs empty.

        Edge cases to handle
        - A wasted turn in the middle of the episode (must not lose its place).
        - An empty plan (game already won): return "COMMAND: look".

        Tests: T1.6, test_walkthrough_recovers_after_wasted_turn
        Stuck? Ask the mentor: "stuck WalkthroughPolicy". Resources: TW-GYM
        """
        # MENTOR-WRITTEN (understanding mode)
        # TextWorld re-plans from the CURRENT state on every step, so taking the first command
        # of that plan never loses its place: no index into the original walkthrough to drift.
        plan = step.info.get("policy_commands") or []
        return PolicyOutput(text=f"COMMAND: {plan[0] if plan else 'look'}")
