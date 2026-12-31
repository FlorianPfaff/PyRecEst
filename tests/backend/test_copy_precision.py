"""Check both public aliases with a default dtype unlike the input array."""

from importlib.util import find_spec

import pytest

from tests.support.backend_runner import run_backend_code


@pytest.mark.backend_portable
@pytest.mark.parametrize("backend", ["numpy", "autograd"])
def test_copy_preserves_array_dtype_values_and_independent_storage(backend):
    if find_spec(backend) is None:
        pytest.skip(f"{backend} is not installed")
    result = run_backend_code(
        backend,
        """
import numpy as np
import pyrecest
import pyrecest.backend as xp

for default, dtype, value in [
    ("float32", "float64", 1.0 + 1e-10),
    ("float32", "complex128", 1.0 + (1.0 + 1e-10) * 1j),
    ("float64", "float32", 1.5),
    ("float64", "complex64", 1.0 + 2.0j),
]:
    xp.set_default_dtype(default)
    for copy in (xp.copy, pyrecest.copy):
        source = np.full((2, 3), value, dtype=dtype)[:, ::2]
        result = copy(source)
        assert result.dtype == source.dtype
        np.testing.assert_array_equal(result, source)
        assert not np.shares_memory(result, source)
        assert copy([1.5]).dtype == np.dtype(default)
        assert copy(1.5).shape == ()
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
