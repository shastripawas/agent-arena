"""Build the chat messages a policy sees on one turn.

The same builder is used in rollouts, training and the demo, so prompt text lives only in
configs/prompt.yaml and only this module turns it into messages.
"""

from __future__ import annotations

from fagent.utils.config import PromptConfig


def build_prompt(
    objective: str,
    history_text: str,
    observation: str,
    admissible: list[str] | None,
    cfg: PromptConfig,
) -> list[dict[str, str]]:
    """Assemble the messages for one turn.

    Contract
    - Returns exactly two messages: {"role": "system", ...} then {"role": "user", ...}.
    - System message: cfg.system followed by cfg.output_format (so it states the COMMAND: format).
      It is identical on every turn of every game.
    - User message contains, in this order: the goal (objective), the history text (if any),
      the newest observation, and, only when cfg.show_admissible is true and admissible is not
      None, the valid commands one per line under cfg.admissible_header. Each part under its
      own short heading.
    - Fixed-for-the-episode text comes before text that changes every turn.
    - Same inputs give the same messages (no randomness, no timestamps).

    Inputs / outputs
    - objective: the game's goal text (info["objective"]).
    - history_text: output of History.render (may be "").
    - observation: the newest text the agent should react to.
    - admissible: currently valid commands, or None.
    - cfg: prompt settings.
    - returns: list of {"role", "content"} dicts.

    Edge cases to handle
    - Empty history (first turn): no empty history section.
    - show_admissible false, or admissible None: no valid-commands section at all.

    Tests: T1.2, test_prompt_format, test_prompt_admissible_switch
    Stuck? Ask the mentor: "stuck build_prompt". Resources: HF-CHAT, GUIDE-PROJECT
    """
    # MENTOR-WRITTEN (understanding mode)
    system = f"{cfg.system}\n\n{cfg.output_format}"

    # Fixed-for-the-episode first (goal), then what grows (history), then what changes
    # every turn (observation, valid commands).
    parts = [f"Goal:\n{objective.strip()}"]
    if history_text:
        parts.append(f"What has happened so far:\n{history_text}")
    parts.append(f"Now:\n{observation.strip()}")
    if cfg.show_admissible and admissible is not None:
        parts.append(f"{cfg.admissible_header}\n" + "\n".join(admissible))  # Phase 3: header from config

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
