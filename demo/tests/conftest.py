from __future__ import annotations

import pytest

from demo.server.data import REPO, Store


@pytest.fixture(scope="session")
def sample() -> Store:
    return Store.fixtures()


@pytest.fixture(scope="session")
def real() -> Store:
    """The real level results. runs/ and data/ are not in git, so a fresh clone skips these tests."""
    if not (REPO / "runs").is_dir() or not (REPO / "data" / "trajectories").is_dir():
        pytest.skip("no runs/ or data/trajectories/ here")
    return Store.real()
