import unittest
from math import pi

import numpy as np
import numpy.testing as npt
import pyrecest.distributions.cart_prod.hypercylindrical_state_space_subdivision_distribution as hsssd_module
from pyrecest.backend import __backend_name__ as backend_name
from pyrecest.backend import all as backend_all
from pyrecest.backend import array
from pyrecest.distributions.cart_prod.custom_hypercylindrical_distribution import (
    CustomHypercylindricalDistribution,
)
from pyrecest.distributions.cart_prod.hypercylindrical_state_space_subdivision_distribution import (
    HypercylindricalStateSpaceSubdivisionDistribution,
)
from pyrecest.distributions.circle.von_mises_distribution import VonMisesDistribution
from pyrecest.distributions.nonperiodic.gaussian_distribution import (
    GaussianDistribution,
)


class HypercylindricalStateSpaceSubdivisionDistributionTest(unittest.TestCase):
    def setUp(self):
        self.vm = VonMisesDistribution(array(0.0), array(2.0))
        self.gauss = GaussianDistribution(array([1.0]), array([[0.25]]))
        self.n = 20

        def fun(x):
            return self.vm.pdf(x[:, 0]) * self.gauss.pdf(x[:, 1:])

        self.fun = fun
        self.chd = CustomHypercylindricalDistribution(fun, 1, 1)

    def test_from_distribution(self):
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        self.assertIsInstance(hcrbd, HypercylindricalStateSpaceSubdivisionDistribution)
        self.assertEqual(hcrbd.bound_dim, 1)
        self.assertEqual(hcrbd.lin_dim, 1)

    def test_from_function(self):
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_function(
            self.fun, self.n, 1, 1
        )
        self.assertIsInstance(hcrbd, HypercylindricalStateSpaceSubdivisionDistribution)

    def test_from_function_rejects_unsupported_dimensions(self):
        with self.assertRaisesRegex(NotImplementedError, "linear dimension"):
            HypercylindricalStateSpaceSubdivisionDistribution.from_function(
                self.fun, self.n, 2, 1
            )

        with self.assertRaisesRegex(NotImplementedError, "bounded dimension"):
            HypercylindricalStateSpaceSubdivisionDistribution.from_function(
                self.fun, self.n, 1, 2
            )

    def test_from_function_rejects_invalid_grid_count(self):
        for no_of_grid_points in (0, -1, 1.5, True, [3]):
            with self.subTest(no_of_grid_points=no_of_grid_points):
                with self.assertRaisesRegex(ValueError, "no_of_grid_points"):
                    HypercylindricalStateSpaceSubdivisionDistribution.from_function(
                        self.fun, no_of_grid_points, 1, 1
                    )

    def test_from_distribution_rejects_invalid_grid_count(self):
        for no_of_grid_points in (0, -1, 1.5, True, [3]):
            with self.subTest(no_of_grid_points=no_of_grid_points):
                with self.assertRaisesRegex(ValueError, "no_of_grid_points"):
                    HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
                        self.chd, no_of_grid_points
                    )

    def test_marginalize_linear(self):
        from pyrecest.distributions.hypertorus.hypertoroidal_grid_distribution import (
            HypertoroidalGridDistribution,
        )

        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        gd_marginal = hcrbd.marginalize_linear()
        self.assertIsInstance(gd_marginal, HypertoroidalGridDistribution)

    def test_marginalize_periodic(self):
        from pyrecest.distributions.nonperiodic.linear_mixture import LinearMixture

        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        lin_marginal = hcrbd.marginalize_periodic()
        self.assertIsInstance(lin_marginal, LinearMixture)

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_pdf_shape(self):
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        test_points = array([[0.0, 1.0], [pi / 2, 0.5], [pi, 1.0]])
        p = hcrbd.pdf(test_points)
        self.assertEqual(array(p).shape, (3,))

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_pdf_nonnegative(self):
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        test_points = array([[0.0, 1.0], [pi / 2, 0.5], [pi, 1.0]])
        p = hcrbd.pdf(test_points)
        self.assertTrue(backend_all(p >= 0.0))

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_pdf_approximation(self):
        """Test that the pdf approximation is reasonably close to the true pdf."""
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        test_points = array([[0.0, 1.0], [pi / 2, 0.5], [pi, 1.0], [3 * pi / 2, 1.5]])
        p_approx = hcrbd.pdf(test_points)
        p_true = self.chd.pdf(test_points)
        npt.assert_allclose(p_approx, p_true, rtol=0.3)

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_mode_reasonable(self):
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_distribution(
            self.chd, self.n
        )
        m = hcrbd.mode()
        self.assertEqual(array(m).shape, (2,))
        # Mode of periodic part should be near 0 (von Mises mean)
        npt.assert_allclose(float(m[0]) % (2 * pi), 0.0, atol=2 * pi / self.n)
        # Mode of linear part should be near 1.0 (Gaussian mean)
        npt.assert_allclose(float(m[1]), 1.0, atol=0.1)

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_sample_shape(self):
        from pyrecest.distributions.circle.circular_uniform_distribution import (
            CircularUniformDistribution,
        )
        from pyrecest.distributions.hypertorus.hypertoroidal_grid_distribution import (
            HypertoroidalGridDistribution,
        )

        n_grid = 10
        gd = HypertoroidalGridDistribution.from_distribution(
            CircularUniformDistribution(), (n_grid,)
        )
        lin_dists = [
            GaussianDistribution(array([0.0]), array([[1.0]])) for _ in range(n_grid)
        ]
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution(gd, lin_dists)
        samples = hcrbd.sample(50)
        self.assertEqual(array(samples).shape, (50, 2))

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_sample_accepts_integer_like_count(self):
        from pyrecest.distributions.circle.circular_uniform_distribution import (
            CircularUniformDistribution,
        )
        from pyrecest.distributions.hypertorus.hypertoroidal_grid_distribution import (
            HypertoroidalGridDistribution,
        )

        n_grid = 10
        gd = HypertoroidalGridDistribution.from_distribution(
            CircularUniformDistribution(), (n_grid,)
        )
        lin_dists = [
            GaussianDistribution(array([0.0]), array([[1.0]])) for _ in range(n_grid)
        ]
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution(gd, lin_dists)

        samples = hcrbd.sample(np.array(4.0))

        self.assertEqual(array(samples).shape, (4, 2))

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_sample_rejects_invalid_count(self):
        from pyrecest.distributions.circle.circular_uniform_distribution import (
            CircularUniformDistribution,
        )
        from pyrecest.distributions.hypertorus.hypertoroidal_grid_distribution import (
            HypertoroidalGridDistribution,
        )

        n_grid = 10
        gd = HypertoroidalGridDistribution.from_distribution(
            CircularUniformDistribution(), (n_grid,)
        )
        lin_dists = [
            GaussianDistribution(array([0.0]), array([[1.0]])) for _ in range(n_grid)
        ]
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution(gd, lin_dists)

        for n in (0, -1, 1.5, True, [3]):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    hcrbd.sample(n)

    def test_numpy_only_methods_reject_other_backends(self):
        from pyrecest.distributions.circle.circular_uniform_distribution import (
            CircularUniformDistribution,
        )
        from pyrecest.distributions.hypertorus.hypertoroidal_grid_distribution import (
            HypertoroidalGridDistribution,
        )

        n_grid = 3
        gd = HypertoroidalGridDistribution.from_distribution(
            CircularUniformDistribution(), (n_grid,)
        )
        lin_dists = [
            GaussianDistribution(array([0.0]), array([[1.0]])) for _ in range(n_grid)
        ]
        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution(gd, lin_dists)

        original_backend_name = hsssd_module.backend_name
        hsssd_module.backend_name = "jax"
        try:
            with self.assertRaisesRegex(NotImplementedError, "numpy backend"):
                hcrbd.pdf(array([[0.0, 0.0]]))

            with self.assertRaisesRegex(NotImplementedError, "numpy backend"):
                hcrbd.mode()

            with self.assertRaisesRegex(NotImplementedError, "numpy backend"):
                hcrbd.sample(1)
        finally:
            hsssd_module.backend_name = original_backend_name

    @unittest.skipIf(
        backend_name != "numpy",
        reason="Not supported on this backend",
    )
    def test_pdf_integrates_to_one(self):
        """Integrate the piecewise-constant angular density and its linear conditionals."""
        from scipy.integrate import quad

        hcrbd = HypercylindricalStateSpaceSubdivisionDistribution.from_function(
            self.fun, self.n, 1, 1
        )
        # Each angular cell has width 2*pi/n and a constant density in the
        # angular coordinate. Sum those cells exactly before integrating in y.
        angles = hcrbd.gd.get_grid().reshape(-1)

        def marginal(y):
            points = np.column_stack((angles, np.full_like(angles, y)))
            return 2 * pi * np.mean(hcrbd.pdf(points))

        integral, _ = quad(marginal, -4, 6)
        npt.assert_allclose(integral, 1.0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
