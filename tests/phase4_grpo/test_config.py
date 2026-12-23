"""configs/train_grpo.yaml loads and carries the decided values."""

import pytest

from fagent.utils.config import load_train, train_from_dict


@pytest.mark.cpu
def test_train_config_decided_values():
    c = load_train()
    assert (c.games_per_step, c.group_size, c.max_turns, c.max_new_tokens) == (16, 8, 30, 96)
    assert (c.minibatches, c.epochs, c.std_floor, c.clip_eps) == (2, 1, 0.1, 0.2)


@pytest.mark.cpu
def test_minibatches_must_split_whole_groups():
    import yaml
    from fagent.utils.config import config_dir

    d = yaml.safe_load((config_dir() / "train_grpo.yaml").read_text())
    d["minibatches"] = 3
    with pytest.raises(ValueError):
        train_from_dict(d)
