import numpy as np
import pyrecest.backend as backend
import pytest
from pyrecest.sampling.leopardi_sampler import (
    get_cap_area,
    get_cap_colatitude,
    get_equal_area_caps,
    get_partition_points_cartesian,
)
from tests.support.backend_runner import run_backend_code

pytestmark = pytest.mark.skipif(
    getattr(backend, "__backend_name__", "numpy") == "jax",
    reason="Leopardi sampling is not supported on the JAX backend",
)


def _as_numpy(value):
    to_numpy = getattr(backend, "to_numpy", None)
    if callable(to_numpy):
        value = to_numpy(value)
    return np.asarray(value)


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_cap_area_round_trip_on_both_hemispheres(dim):
    angles = backend.array([0.0, 0.6, np.pi / 2, 2.4, np.pi])
    areas = get_cap_area(dim, angles)
    assert backend.is_array(areas)
    assert areas.shape == angles.shape
    recovered = [get_cap_colatitude(dim, area) for area in areas]
    np.testing.assert_allclose(recovered, _as_numpy(angles), atol=1e-10, rtol=0)


def test_leopardi_sampler_imports_before_distributions():
    result = run_backend_code(
        "numpy",
        """
from pyrecest.sampling.leopardi_sampler import get_partition_points_cartesian

assert get_partition_points_cartesian(2, 4).shape == (4, 3)
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_symmetric_four_point_partition_uses_two_collars():
    _, n_regions = get_equal_area_caps(2, 4, symmetric=True)

    assert _as_numpy(n_regions).tolist() == [1, 1, 1, 1]


def test_symmetric_four_point_northern_half_has_distinct_points():
    north = _as_numpy(
        get_partition_points_cartesian(
            2,
            4,
            delete_half=True,
            symmetry_type="",
        )
    )

    assert north.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(north, axis=1), 1.0, atol=1e-12)
    assert np.unique(np.round(north, decimals=12), axis=0).shape[0] == 2
    assert np.all(north[:, -1] >= -1e-12)
