"""Clean the game's text before it goes into a prompt.

TextWorld replies carry display clutter: an ASCII-art banner at the start of every game and a
padded status line (`>  ...  -= Room =-score/moves`) after every reply. That clutter cost most of
the history budget in the Phase 2 baseline (62% of turns truncated). Records keep the raw text;
only the prompt and the history see the cleaned version.
"""

from __future__ import annotations

import re

# `>` prompt, padding, then `-= Room =-score/moves` at the very end of a reply.
_STATUS = re.compile(r">\s*-= (.+?) =-\d+/\d+\s*$")
# A banner line: only drawing characters (no letters or digits), e.g. `| $$  \$$`.
_BANNER_LINE = re.compile(r"[ _|\\/$<>]*[_|\\/$][ _|\\/$<>]*")


def clean_observation(text: str) -> str:
    """Return the game text without display clutter, keeping everything the player needs.

    Contract
    - The ASCII-art banner at the start of the opening observation is removed. The text
      after it (the goal sentence, the room heading and description) is kept.
    - The trailing status line (a `>` prompt, padding, then `-= Room =-score/moves`) is
      replaced by a short location note naming the room, e.g. `(You are in: Studio)`.
      The score and move counter are dropped.
    - Runs of blank lines collapse to one blank line; leading and trailing whitespace is
      stripped; the words of the game's actual reply are unchanged.
    - Text with no banner and no status line (for example the runner's invalid-output
      feedback) comes back unchanged apart from the whitespace rule.
    - Idempotent: cleaning cleaned text changes nothing.

    Inputs / outputs
    - text: one raw observation, as TextWorldEnv returns it.
    - returns: the cleaned text.

    Edge cases to handle
    - Empty string; a reply that is only a status line; room names with several words
      ("Recreation Zone").

    Tests: test_observation.py
    Stuck? Ask the mentor: "stuck clean_observation". Resources: TW-GYM
    """
    # MENTOR-WRITTEN (understanding mode)
    # 1. Status line -> short location note (keeps where the player is, drops score/moves).
    text = _STATUS.sub(lambda m: f"\n\n(You are in: {m.group(1)})", text)

    # 2. Drop the leading banner: blank lines and drawing-only lines before the first real text.
    lines = [line.rstrip() for line in text.split("\n")]
    start = 0
    while start < len(lines) and (not lines[start].strip() or _BANNER_LINE.fullmatch(lines[start])):
        start += 1
    text = "\n".join(lines[start:])

    # 3. Collapse blank-line runs; trim.
    return re.sub(r"\n{3,}", "\n\n", text).strip()
