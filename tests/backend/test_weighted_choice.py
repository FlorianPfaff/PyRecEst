"""Public backends must draw only from the positive probability support."""

from importlib.util import find_spec

import pytest

from tests.support.backend_runner import run_backend_code


@pytest.mark.backend_portable
@pytest.mark.parametrize("backend", ["numpy", "autograd", "jax", "pytorch"])
def test_choice_respects_positive_probability_support(backend):
    dependency = "torch" if backend == "pytorch" else backend
    if find_spec(dependency) is None:
        pytest.skip(f"{dependency} is not installed")
    result = run_backend_code(
        backend,
        """
import pytest
import pyrecest.backend as xp

choice = xp.random.choice
for population in (3, xp.array([10, 20, 30])):
    for size in (2, (1, 2)):
        with pytest.raises(ValueError, match="Fewer non-zero entries"):
            choice(population, size=size, replace=False, p=[1.0, 0.0, 0.0])

draws = choice(3, size=(2, 2), replace=True, p=[0.0, 1.0, 0.0])
assert draws.tolist() == [[1, 1], [1, 1]]
draws = choice(3, size=2, replace=False, p=[0.25, 0.0, 0.75])
assert sorted(draws.tolist()) == [0, 2]
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
