"""T0.1: the package and its system dependencies import and run."""

import shutil

import pytest

pytestmark = pytest.mark.cpu


def test_install():
    """T0.1: `import textworld, fagent` succeeds and tw-make is on PATH."""
    import fagent  # noqa: F401
    import textworld  # noqa: F401
    import textworld.gym  # noqa: F401

    assert shutil.which("tw-make"), "tw-make not on PATH: is the right conda env active?"
