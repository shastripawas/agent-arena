"""T1.2: the prompt contains what the policy needs, in the right order."""

from dataclasses import replace

import pytest

from fagent.agent.history import History
from fagent.agent.prompt import build_prompt
from fagent.utils.config import load_prompt

pytestmark = pytest.mark.cpu

GOAL = "Unlock the safe, then take the passkey."
OBS = "You open the safe, revealing a formless passkey."
ADMISSIBLE = ["take formless passkey from safe", "close safe", "look"]


@pytest.fixture
def cfg():
    return replace(load_prompt(), show_admissible=True)


def _history_text():
    h = History()
    h.add("go north", "You arrive in the attic.")
    h.add("go south", "You are back in the shower.")
    h.add("unlock safe with keycard", "You unlock the safe.")
    return h.render(budget=1000)[0]


def test_prompt_contains(cfg):
    """T1.2: goal, latest observation, and prior commands in order."""
    msgs = build_prompt(GOAL, _history_text(), OBS, ADMISSIBLE, cfg)
    user = msgs[1]["content"]
    assert GOAL in user
    assert OBS in user
    positions = [user.index(c) for c in ("go north", "go south", "unlock safe with keycard")]
    assert positions == sorted(positions), "prior commands out of order"


def test_prompt_format(cfg):
    msgs = build_prompt(GOAL, _history_text(), OBS, ADMISSIBLE, cfg)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert set(msgs[0]) == {"role", "content"} and set(msgs[1]) == {"role", "content"}
    assert "COMMAND:" in msgs[0]["content"]
    assert cfg.system in msgs[0]["content"] and cfg.output_format in msgs[0]["content"]
    # Order inside the user message: goal, history, observation, valid commands.
    user = msgs[1]["content"]
    order = [user.index(GOAL), user.index("go north"), user.index(OBS), user.index(ADMISSIBLE[0])]
    assert order == sorted(order)
    # Deterministic.
    assert msgs == build_prompt(GOAL, _history_text(), OBS, ADMISSIBLE, cfg)


def test_system_message_fixed(cfg):
    a = build_prompt(GOAL, "", OBS, ADMISSIBLE, cfg)
    b = build_prompt("A different goal.", _history_text(), "Other text.", ["look"], cfg)
    assert a[0] == b[0]


def test_prompt_admissible_switch(cfg):
    shown = build_prompt(GOAL, "", OBS, ADMISSIBLE, cfg)[1]["content"]
    assert all(c in shown for c in ADMISSIBLE)
    hidden = build_prompt(GOAL, "", OBS, ADMISSIBLE, replace(cfg, show_admissible=False))[1]["content"]
    assert not any(c in hidden for c in ADMISSIBLE)
    none_given = build_prompt(GOAL, "", OBS, None, cfg)[1]["content"]
    assert "close safe" not in none_given


def test_first_turn_no_history(cfg):
    """With empty history the prompt has no leftover history heading: it is the same as with
    history minus the history part, i.e. strictly shorter."""
    with_h = build_prompt(GOAL, _history_text(), OBS, ADMISSIBLE, cfg)[1]["content"]
    without = build_prompt(GOAL, "", OBS, ADMISSIBLE, cfg)[1]["content"]
    assert len(without) < len(with_h) - len(_history_text())
