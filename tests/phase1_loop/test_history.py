"""T1.3: history rendering under a budget."""

import pytest

from fagent.agent.history import History, count_words

pytestmark = pytest.mark.cpu


def _history(n):
    h = History()
    for i in range(n):
        h.add(f"cmd{i}", f"  reply number {i}.  \n")
    return h


def test_add_appends_in_order():
    h = _history(3)
    assert [c for c, _ in h.turns] == ["cmd0", "cmd1", "cmd2"]


def test_render_format_and_order():
    """Two turns, big budget: exact text, oldest first, observations stripped."""
    text, truncated = _history(2).render(budget=1000)
    assert text == "> cmd0\nreply number 0.\n\n> cmd1\nreply number 1."
    assert truncated is False


def test_history_budget():
    """T1.3: small budget keeps the newest whole turns, stays within budget, sets the flag.

    Each rendered turn "> cmdI\\nreply number I." is 5 words (">", "cmdI", "reply", "number", "I.").
    Budget 12 fits two turns (10 words) but not three (15).
    """
    h = _history(10)
    text, truncated = h.render(budget=12, count_tokens=count_words)
    assert count_words(text) <= 12
    assert truncated is True
    assert text == "> cmd8\nreply number 8.\n\n> cmd9\nreply number 9."
    assert len(h.turns) == 10  # render does not change stored turns


def test_exact_fit_not_truncated():
    """Three turns = 15 words; budget exactly 15 keeps all three."""
    text, truncated = _history(3).render(budget=15)
    assert truncated is False
    assert text.startswith("> cmd0")


def test_empty_history():
    assert History().render(budget=10) == ("", False)


def test_newest_turn_over_budget():
    h = History()
    h.add("go east", "a very long reply " * 20)
    assert h.render(budget=5) == ("", True)


def test_custom_counter():
    """count_tokens is used, not a built-in measure: count characters instead of words."""
    h = _history(3)
    text, truncated = h.render(budget=len("> cmd2\nreply number 2."), count_tokens=len)
    assert text == "> cmd2\nreply number 2."
    assert truncated is True
