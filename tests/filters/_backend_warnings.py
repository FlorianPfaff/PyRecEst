"""Expected diagnostics when a filter uses NumPy on a different backend."""

from contextlib import nullcontext

import pytest

from pyrecest.backend import __backend_name__


def warns_outside_numpy(category, match):
    if __backend_name__ == "numpy":
        return nullcontext()
    return pytest.warns(category, match=match)


def association_backend_warning():
    return warns_outside_numpy(
        RuntimeWarning,
        f"{__backend_name__} backend crosses a NumPy/SciPy association boundary",
    )
