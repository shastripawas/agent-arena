"""T1.4 and T1.5: record schema and JSONL round trip."""

import copy

import pytest

from fagent.rollout.recorder import read_episodes, write_episode
from fagent.rollout.schema import EpisodeRecord, SchemaError, TurnRecord, validate

pytestmark = pytest.mark.cpu


def make_episode(seed=1000000, rollout=0, n_turns=2):
    eid = f"L1_s{seed}_r{rollout}"
    turns = [
        TurnRecord(
            episode_id=eid, game_seed=seed, level=1, rollout=rollout, turn=i,
            prompt=[{"role": "system", "content": "rules"}, {"role": "user", "content": f"turn {i}"}],
            model_output=f"thinking...\nCOMMAND: go east {i}" if i % 2 == 0 else "no command here",
            command=f"go east {i}" if i % 2 == 0 else None,
            valid=i % 2 == 0,
            observation=f"reply {i}",
            score=0 if i < n_turns - 1 else 1,
            max_score=1,
            reward=None if i == 0 else 0.1,
            done=i == n_turns - 1,
            history_truncated=False,
            action_token_ids=[151644, 872, i],
            old_logprobs=[-0.1, -1.2345678901234567, -3e-08],
        )
        for i in range(n_turns)
    ]
    return EpisodeRecord(
        episode_id=eid, game_seed=seed, level=1, rollout=rollout, policy="test",
        num_turns=n_turns, invalid_turns=sum(not t.valid for t in turns),
        final_score=1, max_score=1, won=True, lost=False, total_reward=0.1 * (n_turns - 1),
        turns=turns,
    )


def test_record_roundtrip(tmp_path):
    """T1.4: two episodes written to one file read back equal, in order."""
    path = tmp_path / "sub" / "episodes.jsonl"  # parent does not exist yet
    a, b = make_episode(rollout=0, n_turns=3), make_episode(rollout=1, n_turns=2)
    write_episode(path, a)
    write_episode(path, b)  # appends
    assert read_episodes(path) == [a, b]
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 3 + 1 + 2 + 1  # turns + summary, per episode


def test_read_empty_and_trailing_blank(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text("")
    assert read_episodes(p) == []
    ep = make_episode()
    write_episode(p, ep)
    p.write_text(p.read_text() + "\n")
    assert read_episodes(p) == [ep]


def test_unclosed_episode_rejected(tmp_path):
    p = tmp_path / "e.jsonl"
    write_episode(p, make_episode())
    lines = p.read_text().strip().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")  # drop the summary line
    with pytest.raises(SchemaError):
        read_episodes(p)


def test_turn_count_mismatch_rejected(tmp_path):
    p = tmp_path / "e.jsonl"
    write_episode(p, make_episode(n_turns=3))
    lines = p.read_text().strip().splitlines()
    p.write_text("\n".join(lines[1:]) + "\n")  # drop the first turn line
    with pytest.raises(SchemaError):
        read_episodes(p)


def _turn_dict():
    return make_episode().turns[0].to_dict()


def _episode_dict():
    return make_episode().summary_dict()


def test_valid_records_pass():
    validate(_turn_dict())
    validate(_episode_dict())


@pytest.mark.parametrize("field", ["observation", "score", "valid", "prompt", "old_logprobs"])
def test_schema_validation(field):
    """T1.5: a turn record missing a required field is rejected."""
    d = _turn_dict()
    del d[field]
    with pytest.raises(SchemaError):
        validate(d)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("score", "2"),  # string for int
        ("score", True),  # bool is not an int here
        ("valid", 1),  # int for bool
        ("observation", None),  # null not allowed
        ("reward", True),  # bool is not a float
        ("action_token_ids", [1, 2.5]),  # one bad element
        ("old_logprobs", [-0.1, "x"]),
        ("prompt", [{"role": "user", "content": "x"}, "not a dict"]),
        ("schema_version", 99),
    ],
)
def test_schema_wrong_types(field, bad):
    d = _turn_dict()
    d[field] = bad
    with pytest.raises(SchemaError):
        validate(d)


def test_schema_allowed_variants():
    d = _turn_dict()
    d["reward"] = 0  # int is accepted for a float field
    validate(d)
    d["command"] = None  # nullable
    validate(d)


def test_schema_unknown_type_and_extra_field():
    d = _turn_dict()
    d["type"] = "step"
    with pytest.raises(SchemaError):
        validate(d)
    d = _turn_dict()
    d["surprise"] = 1
    with pytest.raises(SchemaError):
        validate(d)
    d = _episode_dict()
    del d["won"]
    with pytest.raises(SchemaError):
        validate(d)


def test_write_validates(tmp_path):
    """Invalid records are rejected at write time, and nothing is written."""
    ep = make_episode()
    bad = copy.deepcopy(ep)
    bad.turns[1].score = "one"
    p = tmp_path / "e.jsonl"
    with pytest.raises(SchemaError):
        write_episode(p, bad)
    assert not p.exists() or p.read_text() == ""
    mismatched = copy.deepcopy(ep)
    mismatched.turns[0].episode_id = "other"
    with pytest.raises(SchemaError):
        write_episode(p, mismatched)
    assert not p.exists() or p.read_text() == ""
