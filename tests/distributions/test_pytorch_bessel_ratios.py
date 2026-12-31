"""PyTorch tensor contracts at the SciPy Bessel function boundary."""

import numpy as np
import pyrecest.backend as backend
import pytest
from pyrecest.distributions.circle.sine_skewed_distributions import bessel_ratio
from pyrecest.distributions.circle.von_mises_distribution import VonMisesDistribution
from scipy.special import ive


@pytest.mark.skipif(backend.__backend_name__ != "pytorch", reason="PyTorch tensors")
@pytest.mark.parametrize("dtype", [backend.float32, backend.float64])
def test_bessel_ratios_preserve_tensor_dtype_and_device(dtype):
    kappa = backend.array([0.25, 2.0, 1000.0], dtype=dtype)
    values = backend.to_numpy(kappa)
    for ratio, expected in (
        (VonMisesDistribution.besselratio(1, kappa), ive(2, values) / ive(1, values)),
        (bessel_ratio(3, kappa), ive(3, values) / ive(0, values)),
    ):
        assert ratio.device == kappa.device
        assert ratio.dtype == kappa.dtype
        np.testing.assert_allclose(backend.to_numpy(ratio), expected)
