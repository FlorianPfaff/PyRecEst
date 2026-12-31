"""The source checkout and wheels must expose the same shared random helpers."""

from importlib.util import find_spec

import pytest

from tests.support.backend_runner import run_backend_code


@pytest.mark.backend_portable
@pytest.mark.parametrize("backend", ["numpy", "autograd"])
def test_shared_random_import_and_uniform_validation(backend):
    if find_spec(backend) is None:
        pytest.skip(f"{backend} is not installed")
    result = run_backend_code(
        backend,
        """
import numpy as np
import pytest
from pyrecest._backend._shared_numpy import random as shared
from pyrecest.backend import random

# Function references must resolve to the same module on every platform.
assert random.choice is shared.choice
assert random.choice.__module__ == shared.__name__
for rng in (shared, random):
    with pytest.raises(TypeError, match="boolean"):
        rng.uniform([0.0, False], [1.0, 2.0], size=2)
    sample = rng.uniform([1.0, 2.0], [1.0, 2.0], size=2)
    np.testing.assert_array_equal(sample, [1.0, 2.0])
""",
    )
    assert result.returncode == 0, result.stderr
