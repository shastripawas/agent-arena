"""T1.1: parse_command on a table of cases."""

import pytest

from fagent.agent.parser import parse_command

pytestmark = pytest.mark.cpu

CASES = [
    # (model output, expected command)
    ("COMMAND: open fridge", "open fridge"),  # clean
    ("I should go east.\nCOMMAND: go east", "go east"),  # thinking first
    ("COMMAND:   take key   ", "take key"),  # extra whitespace
    ("command: look", "look"),  # lower-case marker
    ("Command: Look", "Look"),  # mixed case; command case kept
    ("   COMMAND: inventory", "inventory"),  # leading spaces
    ("\tCOMMAND: look", "look"),  # leading tab
    ("COMMAND:open fridge", "open fridge"),  # no space after colon
    ("COMMAND: go north\nCOMMAND: go south", "go south"),  # two lines: last wins
    ("COMMAND: take key\nCOMMAND:", None),  # last wins even when empty
    ("COMMAND: go east\nsome thinking after it\n", "go east"),  # text after the command line
    ("COMMAND: go east\r\n", "go east"),  # Windows line ending
    ("", None),  # empty
    ("   \n\t\n", None),  # only whitespace
    ("COMMAND:", None),  # empty command
    ("COMMAND:     ", None),  # whitespace-only command
    ("I will write COMMAND: go east", None),  # marker not at line start
    ("thinking\nno command here", None),  # no marker
    ("COMMANDS: go east", None),  # different word
    ("Let me think: COMMAND: x is wrong.\nCOMMAND: unlock chest with key", "unlock chest with key"),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_parser_cases(text, expected):
    """T1.1"""
    assert parse_command(text) == expected


def test_parser_case_count():
    assert len(CASES) >= 15
