import unittest
import warnings

import numpy as np
import numpy.testing as npt
import pyrecest
import pyrecest.backend
from pyrecest.backend import array
from pyrecest.distributions import (
    SphericalHarmonicsDistributionComplex,
    VonMisesFisherDistribution,
)
from pyrecest.filters import VonMisesFisherFilter
from pyrecest.filters.spherical_harmonics_filter import SphericalHarmonicsFilter
from scipy.stats import norm

_skip_non_numpy = unittest.skipIf(
    pyrecest.backend.__backend_name__ != "numpy",  # pylint: disable=no-member
    reason="pysh.SHGrid.from_array requires the numpy backend",
)


class SphericalHarmonicsFilterTest(unittest.TestCase):
    @_skip_non_numpy
    def test_filter_state_rejects_invalid_type(self):
        sh_filter = SphericalHarmonicsFilter(1)

        with self.assertRaisesRegex(TypeError, "SphericalHarmonicsDistributionComplex"):
            sh_filter.filter_state = object()

    @_skip_non_numpy
    def test_set_state_rejects_invalid_type(self):
        sh_filter = SphericalHarmonicsFilter(1)

        with self.assertRaisesRegex(TypeError, "SphericalHarmonicsDistributionComplex"):
            sh_filter.set_state(object())

    @_skip_non_numpy
    def test_predict_identity_rejects_invalid_noise_type(self):
        sh_filter = SphericalHarmonicsFilter(1)

        with self.assertRaisesRegex(TypeError, "SphericalHarmonicsDistributionComplex"):
            sh_filter.predict_identity(object())

    @_skip_non_numpy
    def test_predict_identity_rejects_sqrt_identity_degree_mismatch(self):
        sh_filter = SphericalHarmonicsFilter(2, "sqrt")
        sys_noise = SphericalHarmonicsFilter(3, "identity").filter_state

        with self.assertRaisesRegex(ValueError, "2 \\* state_degree"):
            sh_filter.predict_identity(sys_noise)

    @_skip_non_numpy
    def test_update_identity_rejects_invalid_noise_type(self):
        sh_filter = SphericalHarmonicsFilter(1)

        with self.assertRaisesRegex(TypeError, "SphericalHarmonicsDistributionComplex"):
            sh_filter.update_identity(object(), array([0.0, 0.0, 1.0]))

    @_skip_non_numpy
    def test_update_nonlinear_multiple_rejects_count_mismatch(self):
        sh_filter = SphericalHarmonicsFilter(1)

        with self.assertRaisesRegex(ValueError, "same length"):
            sh_filter.update_nonlinear_multiple([lambda z, x: x[0]], [])

    @_skip_non_numpy
    def test_update_identity(self):
        for transformation in ["identity", "sqrt"]:
            shd_filter = SphericalHarmonicsFilter(10, transformation)
            vmf_filter = VonMisesFisherFilter()

            vmf1 = VonMisesFisherDistribution(array([0.0, 1.0, 0.0]), 1)
            vmf2 = VonMisesFisherDistribution(array([0.0, 0.0, 1.0]), 0.1)

            shd1 = (
                SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                    vmf1, 10, transformation
                )
            )
            shd2 = (
                SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                    vmf2, 10, transformation
                )
            )

            vmf_filter.set_state(vmf1)
            vmf_filter.update_identity(vmf2, array([1.0, 0.0, 0.0]))

            shd_filter.set_state(shd1)
            with self.assertWarnsRegex(
                UserWarning, "SphericalHarmonicsFilter:rotationRequired"
            ):
                shd_filter.update_identity(shd2, array([1.0, 0.0, 0.0]))

            npt.assert_allclose(
                vmf_filter.get_estimate_mean(),
                shd_filter.get_estimate_mean(),
                atol=1e-10,
            )

    @_skip_non_numpy
    def test_constant_likelihoods_preserve_uniform_state_without_warnings(self):
        for transformation in ("identity", "sqrt"):
            with self.subTest(transformation=transformation), warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                sh_filter = SphericalHarmonicsFilter(2, transformation)
                prior = sh_filter.filter_state
                sh_filter.update_identity(prior, array([0.0, 0.0, 1.0]))
                sh_filter.update_nonlinear(lambda z, pts: np.full(pts.shape[1], z), 0.1)
                npt.assert_allclose(
                    sh_filter.filter_state.coeff_mat, prior.coeff_mat, atol=1e-12
                )
                with self.assertRaisesRegex(ValueError, "Normalization:almostZero"):
                    sh_filter.update_nonlinear(
                        lambda z, pts: np.zeros(pts.shape[1]), 0.0
                    )

    @_skip_non_numpy
    def test_update_using_likelihood(self):
        np.random.seed(1)

        pos_true = -1 / np.sqrt(3) * np.ones(3)

        # Generate measurements according to truncated gaussian along x, y, and z axis
        sigma_x = 0.3
        sigma_y = 0.3
        sigma_z = 0.3

        meas_x = self._generate_truncated_normals(pos_true[0], sigma_x, 3)
        meas_y = self._generate_truncated_normals(pos_true[1], sigma_y, 3)
        meas_z = self._generate_truncated_normals(pos_true[2], sigma_z, 3)

        for transformation in ["identity", "sqrt"]:
            sh_filter = SphericalHarmonicsFilter(7, transformation)

            for x in meas_x:
                sh_filter.update_nonlinear(
                    lambda z, x: norm.pdf(z[0], x[0], sigma_x), array([x, 0.0, 0.0])
                )
            for y in meas_y:
                sh_filter.update_nonlinear(
                    lambda z, x: norm.pdf(z[1], x[1], sigma_y), array([0.0, y, 0.0])
                )
            for z in meas_z:
                sh_filter.update_nonlinear(
                    lambda z, x: norm.pdf(z[2], x[2], sigma_z), array([0.0, 0.0, z])
                )

            npt.assert_allclose(sh_filter.get_estimate_mean(), pos_true, atol=0.3)

    @_skip_non_numpy
    def test_update_using_likelihood_multiple(self):
        sigma_x = 0.3
        sigma_y = 0.3
        sigma_z = 0.3
        for transformation in ["identity", "sqrt"]:
            sh_filter1 = SphericalHarmonicsFilter(7, transformation)
            sh_filter2 = SphericalHarmonicsFilter(7, transformation)

            sh_filter1.update_nonlinear(
                lambda z, x: norm.pdf(z[0], x[0], sigma_x),
                array([-1.0 / np.sqrt(3), 0.0, 0.0]),
            )
            sh_filter1.update_nonlinear(
                lambda z, x: norm.pdf(z[1], x[1], sigma_y),
                array([0.0, -1.0 / np.sqrt(3), 0.0]),
            )
            sh_filter1.update_nonlinear(
                lambda z, x: norm.pdf(z[2], x[2], sigma_z),
                array([0.0, 0.0, -1.0 / np.sqrt(3)]),
            )

            sh_filter2.update_nonlinear_multiple(
                [
                    lambda z, x: norm.pdf(z[0], x[0], sigma_x),
                    lambda z, x: norm.pdf(z[1], x[1], sigma_y),
                    lambda z, x: norm.pdf(z[2], x[2], sigma_z),
                ],
                [
                    array([-1.0 / np.sqrt(3), 0.0, 0.0]),
                    array([0.0, -1.0 / np.sqrt(3), 0.0]),
                    array([0.0, 0.0, -1.0 / np.sqrt(3)]),
                ],
            )

            npt.assert_allclose(
                sh_filter2.get_estimate_mean(),
                sh_filter1.get_estimate_mean(),
                atol=2e-4,
            )

    @_skip_non_numpy
    def test_prediction_sqrt_vs_id(self):
        degree = 10
        density_init = VonMisesFisherDistribution(
            array([1.0, 1.0, 0.0]) / np.sqrt(2), 2
        )
        sys_noise = VonMisesFisherDistribution(array([0.0, 0.0, 1.0]), 1)

        shd_init_id = (
            SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                density_init, degree, "identity"
            )
        )
        shd_init_sqrt = (
            SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                density_init, degree, "sqrt"
            )
        )
        shd_noise_id = (
            SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                sys_noise, degree, "identity"
            )
        )
        shd_noise_sqrt = (
            SphericalHarmonicsDistributionComplex.from_distribution_numerical_fast(
                sys_noise, degree, "sqrt"
            )
        )

        sh_filter1 = SphericalHarmonicsFilter(degree, "identity")
        sh_filter2 = SphericalHarmonicsFilter(degree, "sqrt")

        sh_filter1.set_state(shd_init_id)
        sh_filter2.set_state(shd_init_sqrt)

        sh_filter1.predict_identity(shd_noise_id)
        sh_filter2.predict_identity(shd_noise_sqrt)

        np.testing.assert_allclose(
            sh_filter1.state.total_variation_distance_numerical(sh_filter2.state),
            0,
            atol=1e-11,
        )

    # Helper function to generate truncated normals
    def _generate_truncated_normals(self, mu, sigma, n):
        samples = []
        while len(samples) < n:
            sample = np.random.normal(mu, sigma)
            if -1 <= sample <= 1:
                samples.append(sample)
        return samples
