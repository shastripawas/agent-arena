"""T0.4: train / val / test seed ranges never overlap."""

from dataclasses import replace
from itertools import combinations

import pytest

from fagent.envs.splits import seeds_for
from fagent.utils.config import SPLITS, LevelConfig, SeedRange, list_levels, load_level

pytestmark = pytest.mark.cpu


def _with_splits(base: LevelConfig, train, val, test) -> LevelConfig:
    """A copy of `base` with split ranges given as (start, count) pairs."""
    return replace(
        base,
        splits={
            "train": SeedRange(*train),
            "val": SeedRange(*val),
            "test": SeedRange(*test),
        },
    )


@pytest.mark.parametrize("level_no", list_levels())
def test_splits_disjoint(level_no):
    """T0.4: for every level config on disk, the three splits share no seed."""
    level = load_level(level_no)
    seeds = {s: set(seeds_for(level, s)) for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        assert seeds[a].isdisjoint(seeds[b]), f"level {level_no}: {a} and {b} overlap"


def test_split_matches_config(level1):
    """Each split has exactly `count` seeds and begins at `start`."""
    for s in SPLITS:
        r = seeds_for(level1, s)
        assert isinstance(r, range)
        assert len(r) == level1.splits[s].count
        assert r[0] == level1.splits[s].start


def test_split_exact_seeds(level1):
    """Hand-checked: start=10, count=3 is the seeds 10, 11, 12 (not 10..13, not 11..13)."""
    cfg = _with_splits(level1, (10, 3), (20, 1), (30, 5))
    assert list(seeds_for(cfg, "train")) == [10, 11, 12]
    assert list(seeds_for(cfg, "val")) == [20]
    assert list(seeds_for(cfg, "test")) == [30, 31, 32, 33, 34]


def test_touching_ranges_allowed(level1):
    """train = 0,1,2 and val = 3,4 touch but do not overlap."""
    cfg = _with_splits(level1, (0, 3), (3, 2), (100, 1))
    assert list(seeds_for(cfg, "val")) == [3, 4]


@pytest.mark.parametrize("asked", SPLITS)
def test_overlap_rejected(level1, asked):
    """train = 0,1,2 and val = 2,3 share seed 2: every split request must fail."""
    cfg = _with_splits(level1, (0, 3), (2, 2), (100, 1))
    with pytest.raises(ValueError):
        seeds_for(cfg, asked)


@pytest.mark.parametrize("bad", ["Train", "validation", "", "TEST"])
def test_unknown_split_rejected(level1, bad):
    with pytest.raises(ValueError):
        seeds_for(level1, bad)
