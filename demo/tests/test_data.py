"""The data layer: TU0.3, TU5.1, TU5.2, TU5.3, and the import rule behind TU5.4. No fastapi needed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

from demo.server.data import DEMO, REPO, DataError, NotFound, Store, read_prompt, split_reply
from fagent.agent.prompt import build_prompt
from fagent.rollout.recorder import read_episodes
from fagent.rollout.schema import TurnRecord
from fagent.utils.config import PromptConfig

pytestmark = pytest.mark.cpu
FIX = DEMO / "fixtures"


def copy_fixtures(tmp_path):
    shutil.copytree(FIX, tmp_path / "f")
    return tmp_path / "f"


def load(f) -> Store:
    return Store(f / "sources.json", f / "sample_runs", f / "sample_trajectories")


def edit(path, **changes):
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_episode_matches_record_schema(sample):
    """TU0.3: nothing the timeline needs is lost or changed."""
    for run_id in ("sample_trained_l1", "sample_untrained_l1"):
        for rec in read_episodes(FIX / "sample_trajectories" / run_id / "episodes.jsonl"):
            ep = sample.episode(f"{run_id}__{rec.episode_id}")
            assert (ep.score, ep.max_score, ep.num_turns, ep.invalid_turns, ep.total_reward) == (
                rec.final_score, rec.max_score, rec.num_turns, rec.invalid_turns, rec.total_reward)
            assert len(ep.turns) == rec.num_turns
            for t, r in zip(ep.turns, rec.turns):
                assert (t.index, t.command, t.valid, t.score, t.max_score, t.reward) == (
                    r.turn, r.command, r.valid, r.score, r.max_score, r.reward)
                assert t.reasoning and t.reasoning in r.model_output
                assert t.observation == r.observation
            assert [t.outcome for t in ep.turns[:-1]] == [None] * (len(ep.turns) - 1)
            assert ep.turns[-1].outcome == ep.outcome


def test_fixtures_cover_the_states(sample):
    eps = list(sample.episodes.values())
    assert len(eps) >= 6 and {e.outcome for e in eps} == {"won", "lost", "limit"}
    assert any(t.command is None and t.reward < 0 for e in eps for t in e.turns)
    assert len(sample.rows) == 9  # 3 agents x 3 levels
    assert sample.sample and sample.training("sample_training").points


@pytest.mark.parametrize("text, reasoning", [
    ("Go there.\n\nCOMMAND: go east\n", "Go there."),
    ("COMMAND: look", ""),
    ("  command: a\nwait\nCommand: b", "command: a\nwait"),  # only the last one is the command
    ("I will write COMMAND: go east", "I will write COMMAND: go east"),
    ("", ""),
])
def test_split_reply(text, reasoning):
    assert split_reply(text) == reasoning


@pytest.mark.parametrize("history", ["", "> look\nA room.\n\nNow:\nnot a heading"])
def test_prompt_headings(history):
    """Fails if build_prompt's headings change, because Replay reads the prompt back."""
    cfg = PromptConfig("sys", "fmt", True, 100, "fb", "(none)", True, "Pick one:")

    def turn(admissible):
        return TurnRecord("e", 1, 1, 0, 0, build_prompt("Win.", history, "A room.", admissible, cfg),
                          "", None, False, "", 0, 1, None, False, False)

    assert read_prompt(turn(["go east", "look"]), "Pick one:") == ("Win.", "A room.", ["go east", "look"])
    assert read_prompt(turn(None), "Pick one:") == ("Win.", "A room.", None)


def test_filters_and_paging(sample):
    everything = sample.episode_page(limit=None)
    assert everything.total == len(everything.items) == 36
    won = sample.episode_page(agent="trained", level=1, outcome="won")
    assert won.total == 4 and {(e.agent, e.level, e.outcome) for e in won.items} == {("trained", 1, "won")}
    pages = [e.id for o in range(0, 36, 10) for e in sample.episode_page(limit=10, offset=o).items]
    assert pages == [e.id for e in everything.items]
    assert sample.episode_page(offset=999).items == []


def test_unknown_ids(sample):
    for call in (lambda: sample.episode("nope"), lambda: sample.training("../../etc/passwd")):
        with pytest.raises(NotFound):
            call()


def test_missing_agent_is_left_out(tmp_path):
    """Before level 2 is trained its row is absent, never zero."""
    f = copy_fixtures(tmp_path)
    src = json.loads((f / "sources.json").read_text())
    del src["levels"][1]["runs"]["trained"]
    (f / "sources.json").write_text(json.dumps(src))
    assert ("trained", 2) not in {(r.agent, r.level) for r in load(f).rows}


@pytest.mark.parametrize("name, changes, message", [
    ("metrics.json", {"win_rate": 0.5}, "win rate differs"),
    ("metrics.json", {"split": "val"}, "test split"),
    ("metrics.json", {"n_episodes": 5}, "differ in number"),
    ("metrics.json", {"sample": False}, "must carry"),
    ("config.json", {"level": {"level": 1, "splits": {"test": {"start": 5, "count": 9}}}}, "non-test seeds"),
])
def test_bad_runs_are_refused(tmp_path, name, changes, message):
    f = copy_fixtures(tmp_path)
    edit(f / "sample_runs" / "sample_trained_l1" / name, **changes)
    with pytest.raises(DataError, match=message):
        load(f)


def test_sample_data_never_passes_as_real(tmp_path):
    f = copy_fixtures(tmp_path)
    edit(f / "sources.json", sample=False)
    with pytest.raises(DataError, match="sample data listed as a real run"):
        load(f)


def test_real_metrics_roundtrip(real):
    """TU5.1 and TU5.2: every served number equals the one in the file it cites."""
    assert real.sample is False
    for row in real.rows:
        m = json.loads((REPO / row.source).read_text())
        assert (row.n, row.split) == (m["n_episodes"], "test")
        assert (row.win_rate.value, list(row.win_rate.ci)) == (m["win_rate"], m["win_rate_ci"])
        assert (row.score.value, list(row.score.ci)) == (m["mean_norm_score"], m["mean_norm_score_ci"])
        assert (row.turns_to_win.value, row.invalid_rate.value) == (m["mean_turns_on_wins"], m["invalid_rate"])
    for run_id, curve in real.training_runs.items():
        rows = [json.loads(line) for line in (REPO / curve.source).read_text().splitlines()]
        assert [p.mean_return for p in curve.points] == [r["mean_return"] for r in rows if r["kind"] == "train"]


def test_real_episodes_are_clean(real):
    """TU5.3 (seeds are checked on load), plus: no display clutter and every prompt was understood."""
    assert len(real.episodes) == sum(r.n for r in real.rows)
    for e in real.episodes.values():
        assert e.objective and e.opening_observation
        for t in e.turns:
            assert t.valid_commands, (e.id, t.index)
            assert "$$" not in t.observation and "=-0/" not in t.observation


def test_no_heavy_imports():
    """TU5.4: replay and export run without torch, textworld or yaml."""
    code = ("import sys; from demo.server.data import Store; import demo.export_static; Store.fixtures(); "
            "print([m for m in ('torch','transformers','textworld','yaml','numpy','fastapi') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
