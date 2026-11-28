"""Extract the game command from a policy's raw text output.

The model writes free text; only the final `COMMAND:` line is sent to the game. Anything
that does not yield a command becomes a wasted (invalid) turn.
"""

from __future__ import annotations


def parse_command(text: str) -> str | None:
    """Extract the game command from one model output.

    Contract
    - The command is on a line that starts with "COMMAND:" (any letter case; leading
      whitespace, including tabs, allowed). "COMMAND:" in the middle of a line does not count.
    - If several such lines exist, the last one wins, even if it is empty.
    - Return the text after the colon, stripped of surrounding whitespace, with its letter
      case unchanged. Return None if there is no such line or the command is empty.

    Inputs / outputs
    - text: the full raw model output, thinking included.
    - returns: the command string, or None.

    Edge cases to handle
    - Empty string; only whitespace; "COMMAND:" with nothing after it.
    - "COMMAND:open fridge" (no space after the colon).
    - Windows line endings ("\\r\\n").
    - "COMMANDS: go east" (a different word, not a command line).
    - "I will write COMMAND: go east" (not at the start of the line).

    Tests: T1.1
    Stuck? Ask the mentor: "stuck parse_command". Resources: PY-TEST
    """
    # MENTOR-WRITTEN (understanding mode)
    command: str | None = None
    for line in text.splitlines():  # splitlines also handles "\r\n"
        stripped = line.lstrip()
        # Only at the start of a line, so "... COMMAND: x" inside the thinking does not count.
        if stripped[: len(MARKER)].upper() == MARKER:
            command = stripped[len(MARKER) :].strip()  # later lines overwrite: last one wins
    return command or None  # "" (empty command) -> None


MARKER = "COMMAND:"
