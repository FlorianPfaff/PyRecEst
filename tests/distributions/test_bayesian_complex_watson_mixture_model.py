import math
import unittest

import numpy as np
import numpy.testing as npt
import pyrecest.backend

# pylint: disable=no-name-in-module,no-member,redefined-builtin
from pyrecest.backend import (
    all,
    allclose,
    array,
    concatenate,
    exp,
    eye,
    isreal,
    linalg,
    ones,
    random,
    zeros,
)
from pyrecest.distributions.hypersphere_subset.bayesian_complex_watson_mixture_model import (
    BayesianComplexWatsonMixtureModel,
    _complex_bingham_first_order_moments,
    _simplex_integral,
)
from pyrecest.distributions.hypersphere_subset.complex_watson_distribution import (
    ComplexWatsonDistribution,
)


def _make_unit_vectors(D, N):
    Z = random.normal(size=(D, N)) + 1j * random.normal(size=(D, N))
    Z /= linalg.norm(Z, axis=0)
    return Z


class TestSimplexIntegralMixture(unittest.TestCase):
    def test_D2(self):
        a, b = 2.0, 1.0
        expected = float((exp(a) - exp(b)) / (a - b))
        self.assertAlmostEqual(
            float(_simplex_integral(array([a, b]))), expected, places=6
        )

    def test_D3(self):
        Lambda = array([2.0, 1.0, 0.0])
        expected = float(exp(2)) / 2 - float(exp(1)) + 0.5
        self.assertAlmostEqual(float(_simplex_integral(Lambda)), expected, places=5)

    def test_equal_nodes(self):
        self.assertAlmostEqual(_simplex_integral(zeros(4)), 1.0 / 6.0)


@unittest.skipIf(
    pyrecest.backend.__backend_name__ == "jax",  # pylint: disable=no-member
    reason="Not supported on JAX backend",
)
class TestComplexBinghamFirstOrderMoments(unittest.TestCase):
    def test_large_gap_preserves_close_modes(self):
        # As the last axis loses mass, the first two approach the D=2 case.
        moments = _complex_bingham_first_order_moments([0.0, -1.0, -1e12], 3)
        expected = 1.0 / math.expm1(1.0)
        npt.assert_allclose(moments, [expected, 1.0 - expected, 0.0], atol=2e-12)

    def test_concentrated_high_dimensional_moments(self):
        # The total mass outside the mode is Gamma(D-1, rate=kappa)
        # conditioned on [0, 1]. The upper tail here is below machine precision.
        D, kappa = 99, 1e5
        spectrum = np.full(D, -kappa)
        spectrum[0] = 0.0
        moments = _complex_bingham_first_order_moments(spectrum, D)
        expected = np.full(D, 1.0 / kappa)
        expected[0] = 1.0 - (D - 1) / kappa
        npt.assert_allclose(moments, expected, rtol=1e-7)

    def test_uniform_zero_eigenvalues(self):
        D = 3
        Lambda = zeros(D)
        moments = _complex_bingham_first_order_moments(Lambda, D)
        npt.assert_allclose(moments, ones(D) / D, atol=1e-2)

    def test_sum_to_one(self):
        D = 4
        Lambda = array([0.0, -1.0, -2.0, -3.0])
        moments = _complex_bingham_first_order_moments(Lambda, D)
        self.assertAlmostEqual(float(moments.sum()), 1.0, places=5)

    def test_largest_eigenvalue_largest_moment(self):
        D = 3
        Lambda = array([0.0, -5.0, -10.0])
        moments = _complex_bingham_first_order_moments(Lambda, D)
        self.assertGreater(float(moments[0]), float(moments[1]))
        self.assertGreater(float(moments[1]), float(moments[2]))


@unittest.skipIf(
    pyrecest.backend.__backend_name__ == "jax",  # pylint: disable=no-member
    reason="Not supported on JAX backend",
)
class TestQuadraticExpectation(unittest.TestCase):
    def test_shifted_parameters_match_exact_complex_two_dimensional_moment(self):
        # Along the mode, |z_1|^2 has density proportional to exp(kappa*x)
        # on [0, 1]. The mean is the log derivative of expm1(kappa)/kappa.
        u = np.array([1.0, 1.0j]) / np.sqrt(2.0)
        A = np.outer(u, u.conj())
        for kappa in (0.25, 1.0, 10.0, 1000.0):
            with self.subTest(kappa=kappa):
                B = kappa * A
                shifts = (0.0, -kappa, 20.0)
                params = np.stack([B + c * np.eye(2) for c in shifts], axis=2)
                result = BayesianComplexWatsonMixtureModel.quadratic_expectation(
                    A, params
                )
                expected = -1.0 / math.expm1(-kappa) - 1.0 / kappa
                npt.assert_allclose(result, expected, rtol=1e-7, atol=1e-9)

    def test_repeated_eigenspace_has_equal_moments(self):
        # In C^3 the tilted coordinate has base density 2*(1-x) on [0, 1].
        kappa = 5.0
        top = math.expm1(kappa) / (math.expm1(kappa) - kappa) - 2.0 / kappa
        other = (1.0 - top) / 2.0
        dyads = np.stack([np.diag(row) for row in np.eye(3)], axis=2)
        B = np.diag([-kappa, 0.0, -kappa])
        result = BayesianComplexWatsonMixtureModel.quadratic_expectation(dyads, B)
        npt.assert_allclose(result[:, 0], [other, top, other], rtol=1e-7)

    def test_scalar_identity_is_uniform_at_any_offset(self):
        B = np.stack([c * np.eye(3) for c in (-10.0, 0.0, 10.0)], axis=2)
        result = BayesianComplexWatsonMixtureModel.quadratic_expectation(
            np.diag([1.0, 0.0, 0.0]), B
        )
        npt.assert_allclose(result, 1.0 / 3.0, atol=1e-10)

    def test_identity_input_equals_moments_sum(self):
        """E[z^H I z] = E[|z|^2] = 1 by definition."""
        D = 3
        K = 2
        B = zeros((D, D, K), dtype=complex)
        I_3d = eye(D, dtype=complex)[:, :, None]
        E = BayesianComplexWatsonMixtureModel.quadratic_expectation(I_3d, B)
        npt.assert_allclose(E, ones((1, K)), atol=1e-8)

    def test_shape(self):
        D = 4
        N = 10
        K = 3
        Z = _make_unit_vectors(D, N)
        dp = Z[:, None, :] * Z.conj()[None, :, :]
        dp = dp.reshape(D, D, N)
        B = zeros((D, D, K), dtype=complex)
        E = BayesianComplexWatsonMixtureModel.quadratic_expectation(dp, B)
        self.assertEqual(E.shape, (N, K))

    def test_real_output(self):
        D = 3
        N = 5
        K = 2
        Z = _make_unit_vectors(D, N)
        dp = (Z[:, None, :] * Z.conj()[None, :, :]).reshape(D, D, N)
        B = zeros((D, D, K), dtype=complex)
        E = BayesianComplexWatsonMixtureModel.quadratic_expectation(dp, B)
        self.assertTrue(all(isreal(E)))


class TestBayesianComplexWatsonMixtureModelConstructor(unittest.TestCase):
    def test_basic_construction(self):
        D, K = 3, 2
        B = zeros((D, D, K), dtype=complex)
        concentrations = array([5.0, 10.0])
        alpha = array([1.0, 1.0])
        model = BayesianComplexWatsonMixtureModel(B, concentrations, alpha)
        self.assertEqual(model.K, K)
        self.assertEqual(model.dim, D)

    def test_non_hermitian_B_raises(self):
        D, K = 2, 1
        B = ones((D, D, K), dtype=complex) * (1 + 1j)
        with self.assertRaisesRegex(ValueError, "Hermitian"):
            BayesianComplexWatsonMixtureModel(B, array([1.0]), array([1.0]))

    def test_constructor_rejects_invalid_B_shape(self):
        B = zeros((2, 2), dtype=complex)

        with self.assertRaisesRegex(ValueError, "shape"):
            BayesianComplexWatsonMixtureModel(B, array([1.0]), array([1.0]))

    def test_constructor_rejects_component_count_mismatch(self):
        B = zeros((2, 2, 2), dtype=complex)

        with self.assertRaisesRegex(ValueError, "B.shape"):
            BayesianComplexWatsonMixtureModel(B, array([1.0]), array([1.0]))

    def test_constructor_rejects_too_few_B_components(self):
        B = zeros((2, 2, 1), dtype=complex)

        with self.assertRaisesRegex(ValueError, "B.shape"):
            BayesianComplexWatsonMixtureModel(B, array([1.0, 1.0]), array([1.0, 1.0]))

    def test_constructor_rejects_concentration_count_mismatch(self):
        B = zeros((2, 2, 1), dtype=complex)

        with self.assertRaisesRegex(ValueError, "concentrations"):
            BayesianComplexWatsonMixtureModel(B, array([1.0, 2.0]), array([1.0]))

    def test_constructor_rejects_too_few_concentrations(self):
        B = zeros((2, 2, 2), dtype=complex)

        with self.assertRaisesRegex(ValueError, "concentrations"):
            BayesianComplexWatsonMixtureModel(B, array([1.0]), array([1.0, 1.0]))


class TestParametersDefault(unittest.TestCase):
    def test_keys_present(self):
        params = BayesianComplexWatsonMixtureModel.parameters_default(4, 3)
        self.assertIn("initial", params)
        self.assertIn("prior", params)
        self.assertIn("I", params)
        self.assertIn("B", params["initial"])
        self.assertIn("kappa", params["initial"])
        self.assertIn("alpha", params["initial"])

    def test_shapes(self):
        D, K = 5, 4
        params = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        self.assertEqual(params["initial"]["B"].shape, (D, D, K))
        self.assertEqual(len(params["initial"]["alpha"]), K)


@unittest.skipIf(
    pyrecest.backend.__backend_name__ == "jax",  # pylint: disable=no-member
    reason="Not supported on JAX backend",
)
class TestFitDefault(unittest.TestCase):
    def test_feature_dimension_limit_raises(self):
        Z = zeros((100, 1), dtype=complex)
        with self.assertRaisesRegex(ValueError, "D < 100"):
            BayesianComplexWatsonMixtureModel.fit_default(Z, 1)

    def test_fit_returns_model(self):
        D, K, N = 3, 2, 50
        Z = _make_unit_vectors(D, N)
        model, _ = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        self.assertIsInstance(model, BayesianComplexWatsonMixtureModel)
        self.assertEqual(model.K, K)
        self.assertEqual(model.dim, D)

    def test_posterior_keys(self):
        D, K, N = 3, 2, 30
        Z = _make_unit_vectors(D, N)
        _, posterior = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        for key in ("B", "kappa", "alpha", "gamma"):
            self.assertIn(key, posterior)

    def test_gamma_sums_to_one(self):
        D, K, N = 3, 2, 40
        Z = _make_unit_vectors(D, N)
        _, posterior = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        gamma = posterior["gamma"]
        npt.assert_allclose(gamma.sum(axis=1), ones(N), atol=1e-8)

    def test_alpha_positive(self):
        D, K, N = 3, 2, 40
        Z = _make_unit_vectors(D, N)
        _, posterior = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        self.assertTrue(all(posterior["alpha"] > 0))

    def test_kappa_nonnegative(self):
        D, K, N = 3, 3, 60
        Z = _make_unit_vectors(D, N)
        _, posterior = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        self.assertTrue(all(posterior["kappa"] >= 0))

    def test_B_hermitian_after_fit(self):
        D, K, N = 3, 2, 40
        Z = _make_unit_vectors(D, N)
        model, _ = BayesianComplexWatsonMixtureModel.fit_default(Z, K)
        for k in range(K):
            self.assertTrue(
                allclose(model.B[:, :, k], model.B[:, :, k].conj().T, atol=1e-8),
                msg=f"B[:,:,{k}] is not Hermitian",
            )

    def test_fit_two_cluster_recovery(self):
        """Fit on data from two distinct clusters should assign high weight to each."""
        D = 3
        # Two orthogonal modes
        mu1 = array([1.0, 0.0, 0.0], dtype=complex)
        mu2 = array([0.0, 1.0, 0.0], dtype=complex)
        dist1 = ComplexWatsonDistribution(mu1, 20.0)
        dist2 = ComplexWatsonDistribution(mu2, 20.0)
        Z = concatenate([dist1.sample(60).T, dist2.sample(60).T], axis=1)
        K = 2
        params = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        params["I"] = 50
        _, posterior = BayesianComplexWatsonMixtureModel.fit(Z, params)
        # Both components should have non-trivial assignment
        N_k = posterior["gamma"].sum(axis=0)
        self.assertGreater(float(min(N_k)), 10.0)


@unittest.skipIf(
    pyrecest.backend.__backend_name__ == "jax",  # pylint: disable=no-member
    reason="Not supported on JAX backend",
)
class TestEstimatePosteriorValidation(unittest.TestCase):
    def test_missing_initial_B_raises(self):
        D, K, N = 2, 1, 3
        Z = _make_unit_vectors(D, N)
        params = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        del params["initial"]["B"]

        with self.assertRaisesRegex(ValueError, "initial.B"):
            BayesianComplexWatsonMixtureModel.estimate_posterior(Z, params)

    def test_initial_B_must_be_hermitian(self):
        D, K, N = 2, 1, 3
        Z = _make_unit_vectors(D, N)
        params = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        B = zeros((D, D, K), dtype=complex)
        B[0, 1, 0] = 1.0
        params["initial"]["B"] = B

        with self.assertRaisesRegex(ValueError, "initial B.*Hermitian"):
            BayesianComplexWatsonMixtureModel.estimate_posterior(Z, params)

    def test_saliencies_must_match_sample_count(self):
        D, K, N = 2, 1, 3
        Z = _make_unit_vectors(D, N)
        params = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        params["prior"]["saliencies"] = array([1.0, 1.0])

        with self.assertRaisesRegex(ValueError, "saliencies"):
            BayesianComplexWatsonMixtureModel.estimate_posterior(Z, params)


if __name__ == "__main__":
    unittest.main()
