import unittest

import numpy.testing as npt
import pyrecest.backend
from pyrecest.backend import array, pi
from pyrecest.distributions.circle.piecewise_constant_distribution import (
    PiecewiseConstantDistribution,
)
from pyrecest.filters.piecewise_constant_filter import PiecewiseConstantFilter


def _wrapped_additive_model(x, noise):
    # A uniform draw keeps the bin with probability 1/4, otherwise swaps it.
    # Both offsets require wrapping and the jump is on a quadrature split.
    return x + (-2.0 * pi if noise < pi / 2 else 3.0 * pi)


@unittest.skipUnless(
    pyrecest.backend.__backend_name__ == "numpy",  # pylint: disable=no-member
    "SciPy numerical integration regression is NumPy-only.",
)
class TestPiecewiseConstantFilterCircularWrapping(unittest.TestCase):
    def setUp(self):
        self.uniform_noise = PiecewiseConstantDistribution(array([1.0]))

    def test_system_matrix_wraps_additive_model_outputs(self):
        matrix = PiecewiseConstantFilter.calculate_system_matrix_numerically(
            2,
            _wrapped_additive_model,
            self.uniform_noise,
        )

        npt.assert_allclose(matrix, [[0.25, 0.75], [0.75, 0.25]])
        npt.assert_allclose(matrix.sum(axis=0), 1.0)

    def test_measurement_matrix_wraps_additive_model_outputs(self):
        matrix = PiecewiseConstantFilter.calculate_measurement_matrix_numerically(
            2,
            2,
            _wrapped_additive_model,
            self.uniform_noise,
        )

        npt.assert_allclose(matrix, [[0.25, 0.75], [0.75, 0.25]])
        npt.assert_allclose(matrix.sum(axis=0), 1.0)


if __name__ == "__main__":
    unittest.main()
