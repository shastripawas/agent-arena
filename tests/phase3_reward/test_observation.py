"""Observation cleaning (Phase 3 prompt fix, DECISIONS.md 2026-12-06). Strings are real TextWorld output."""

import pytest

from fagent.agent.observation import clean_observation

PAD = " " * 128

# Opening observation of a level-1 game (banner, goal sentence, room, status line), verbatim.
OPENING = "\n\n\n\n                    ________  ________  __    __  ________        \n                   |        \\|        \\|  \\  |  \\|        \\       \n                    \\$$$$$$$$| $$$$$$$$| $$  | $$ \\$$$$$$$$       \n                      | $$   | $$__     \\$$\\/  $$   | $$          \n                      | $$   | $$  \\     >$$  $$    | $$          \n                      | $$   | $$$$$    /  $$$$\\    | $$          \n                      | $$   | $$_____ |  $$ \\$$\\   | $$          \n                      | $$   | $$     \\| $$  | $$   | $$          \n                       \\$$    \\$$$$$$$$ \\$$   \\$$    \\$$          \n              __       __   ______   _______   __        _______  \n             |  \\  _  |  \\ /      \\ |       \\ |  \\      |       \\ \n             | $$ / \\ | $$|  $$$$$$\\| $$$$$$$\\| $$      | $$$$$$$\\\n             | $$/  $\\| $$| $$  | $$| $$__| $$| $$      | $$  | $$\n             | $$  $$$\\ $$| $$  | $$| $$    $$| $$      | $$  | $$\n             | $$ $$\\$$\\$$| $$  | $$| $$$$$$$\\| $$      | $$  | $$\n             | $$$$  \\$$$$| $$__/ $$| $$  | $$| $$_____ | $$__/ $$\n             | $$$    \\$$$ \\$$    $$| $$  | $$| $$     \\| $$    $$\n              \\$$      \\$$  \\$$$$$$  \\$$   \\$$ \\$$$$$$$$ \\$$$$$$$ \n\nGet ready to pick stuff up and put it in places, because you've just entered TextWorld! Here is your task for today. First of all, you could, like, look and see that the cabinet in the studio is opened. Then, take the TextWorld latchkey from the cabinet. Then, move east. Once you get through with that, make sure that the TextWorld safe is unlocked with the TextWorld latchkey. Once that's all handled, you can stop!\n\n-= Studio =-\nYou've just shown up in a studio. Okay, just remember what you're here to do, and everything will go great.\n\nYou rest your hand against a wall, but you miss the wall and fall onto a cabinet.\n\nYou need an unblocked exit? You should try going east.\n\n>                                                                                                                                -= Studio =-0/1"

REPLY = "\nYou open the cabinet, revealing a TextWorld latchkey.\n\n\n>" + PAD + "-= Studio =-0/3"
REPLY_MULTIWORD_ROOM = "\nYou can't go that way.\n\n\n>" + PAD + "-= Recreation Zone =-0/2"
STATUS_ONLY = "\n\n>" + PAD + "-= Kitchen =-0/7"
FEEDBACK = "Your last reply had no line starting with COMMAND:, so nothing was sent to the game. That turn was used up."


@pytest.mark.cpu
def test_reply_status_line_becomes_location_note():
    assert clean_observation(REPLY) == (
        "You open the cabinet, revealing a TextWorld latchkey.\n\n(You are in: Studio)"
    )


@pytest.mark.cpu
def test_multiword_room_name():
    assert clean_observation(REPLY_MULTIWORD_ROOM) == "You can't go that way.\n\n(You are in: Recreation Zone)"


@pytest.mark.cpu
def test_status_only_reply():
    assert clean_observation(STATUS_ONLY) == "(You are in: Kitchen)"


@pytest.mark.cpu
def test_opening_banner_removed_content_kept():
    out = clean_observation(OPENING)
    assert "$$" not in out and "________" not in out          # banner gone
    assert out.startswith("Get ready to pick stuff up")        # goal sentence is the first text
    assert "-= Studio =-\nYou've just shown up in a studio." in out  # room heading + description kept
    assert "You should try going east." in out
    assert out.endswith("(You are in: Studio)")
    assert "0/1" not in out and PAD not in out                 # score/moves and padding gone
    assert "\n\n\n" not in out                                 # blank-line runs collapsed


@pytest.mark.cpu
def test_text_without_clutter_unchanged():
    assert clean_observation(FEEDBACK) == FEEDBACK
    assert clean_observation("  You take the key.\n\n\n\nIt is cold.  ") == "You take the key.\n\nIt is cold."


@pytest.mark.cpu
def test_empty():
    assert clean_observation("") == ""


@pytest.mark.cpu
@pytest.mark.parametrize("text", [OPENING, REPLY, REPLY_MULTIWORD_ROOM, STATUS_ONLY, FEEDBACK, ""])
def test_idempotent(text):
    once = clean_observation(text)
    assert clean_observation(once) == once
