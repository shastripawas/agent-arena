"""Append-only record of past turns, rendered into the prompt under a size budget.

This is the agent's only memory in Phase 1. Whether anything was dropped matters later:
truncation breaks the single-pass log-probability trick (TG §12, test T2.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


def count_words(text: str) -> int:
    """Default size measure for Phase 1: number of whitespace-separated words."""
    return len(text.split())


@dataclass
class History:
    """Past turns of one episode, oldest first, as (command, observation) pairs."""

    turns: list[tuple[str, str]] = field(default_factory=list)

    def add(self, command: str, observation: str) -> None:
        """Record one finished turn.

        Contract
        - Appends (command, observation) at the end. Never removes or edits earlier turns.

        Tests: T1.3
        Stuck? Ask the mentor: "stuck History.add". Resources: GUIDE-PROJECT
        """
        # MENTOR-WRITTEN (understanding mode)
        self.turns.append((command, observation))

    def render(self, budget: int, count_tokens: Callable[[str], int] = count_words) -> tuple[str, bool]:
        """Render as much recent history as fits the budget.

        Contract
        - Each turn is rendered as "> {command}\\n{observation}" with the observation stripped
          of surrounding whitespace; turns are joined by one blank line ("\\n\\n"), oldest first.
        - Keeps only whole turns: the longest run of the NEWEST turns whose rendered text
          satisfies count_tokens(text) <= budget. Older turns are the ones dropped.
        - Returns (text, truncated): truncated is True exactly when at least one turn was dropped.
        - Does not change the stored turns.

        Inputs / outputs
        - budget: maximum size of the returned text, in count_tokens units.
        - count_tokens: function measuring text size (words in Phase 1, tokens from Phase 2).
        - returns: (rendered text, truncated flag).

        Edge cases to handle
        - Empty history -> ("", False).
        - The newest turn alone is over budget -> ("", True).
        - Everything fits exactly at the budget -> nothing dropped.

        Tests: T1.3
        Stuck? Ask the mentor: "stuck History.render". Resources: GUIDE-PROJECT
        """
        # MENTOR-WRITTEN (understanding mode)
        if not self.turns:
            return "", False
        blocks = [f"> {command}\n{observation.strip()}" for command, observation in self.turns]

        # Grow a window backwards from the newest turn while it still fits the budget.
        kept = 0
        for k in range(1, len(blocks) + 1):
            if count_tokens("\n\n".join(blocks[-k:])) > budget:
                break
            kept = k

        text = "\n\n".join(blocks[-kept:]) if kept else ""
        return text, kept < len(blocks)
