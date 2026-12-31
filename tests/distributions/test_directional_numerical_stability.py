"""Numerical properties of circular and hyperspherical distributions."""

import numpy as np
import pytest
from pyrecest.backend import array, to_numpy
from pyrecest.distributions import (
    VonMisesDistribution,
    VonMisesFisherDistribution,
    WrappedNormalDistribution,
)
from scipy.stats import norm, vonmises, vonmises_fisher


@pytest.mark.parametrize("sigma", [0.7, 4.0, 8.0, 10.0, 100.0])
def test_wrapped_normal_density_and_cdf_agree_across_cut(sigma):
    dist = WrappedNormalDistribution(0.0, sigma)
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def integrate(start, length):
        points = start + (nodes + 1.0) * (length / 2.0)
        return (length / 2.0) * (weights @ to_numpy(dist.pdf(array(points))))

    np.testing.assert_allclose(integrate(0.0, 2 * np.pi), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(float(dist.cdf(np.pi)), 0.5, atol=1e-12, rtol=0)
    start, length = 5.2, 1.7
    end = (start + length) % (2 * np.pi)
    np.testing.assert_allclose(
        float(dist.cdf(end, starting_point=start)),
        integrate(start, length),
        atol=1e-12,
        rtol=0,
    )


def test_wrapped_normal_explicit_truncation_overrides_uniform_approximation():
    dist = WrappedNormalDistribution(0.0, 100.0)
    central = norm(scale=100.0)
    np.testing.assert_allclose(float(dist.pdf(1.0, m=0)), central.pdf(1.0))
    np.testing.assert_allclose(
        float(dist.cdf(1.0, n_wraps=0)), central.cdf(1.0) - central.cdf(0.0)
    )


@pytest.mark.parametrize("order", [1, 3, 7])
def test_concentrated_von_mises_moment_and_conjugate(order):
    mu, kappa = 1.0, 10000.0
    dist = VonMisesDistribution(mu, kappa)
    # A dense periodic grid resolves the narrow peak independently of quadrature
    # routines that can miss it entirely.
    xs = np.linspace(0.0, 2 * np.pi, 4096, endpoint=False)
    weights = vonmises.pdf(xs, kappa, loc=mu) * (2 * np.pi / xs.size)
    expected = weights @ np.exp(1j * order * xs)
    positive = to_numpy(dist.trigonometric_moment(order))
    negative = to_numpy(dist.trigonometric_moment(-order))
    np.testing.assert_allclose(positive, expected, rtol=1e-10)
    np.testing.assert_allclose(negative, np.conj(positive), rtol=1e-10)


def test_von_mises_log_density_at_mode_and_antipode():
    dist = VonMisesDistribution(0.0, 1000.0)
    xs = np.array([0.0, np.pi])
    np.testing.assert_allclose(
        to_numpy(dist.ln_pdf(array(xs))), vonmises.logpdf(xs, 1000.0)
    )


def test_von_mises_log_density_honors_explicit_normalization():
    dist = VonMisesDistribution(0.0, 1000.0, norm_const=3.0)
    np.testing.assert_allclose(float(dist.ln_pdf(np.pi)), -1000.0 - np.log(3.0))


def test_von_mises_fisher_log_density_at_mode_and_antipode():
    mu = np.array([1.0, 0.0, 0.0])
    dist = VonMisesFisherDistribution(array(mu), 1000.0)
    xs = np.stack((mu, -mu))
    np.testing.assert_allclose(
        to_numpy(dist.ln_pdf(array(xs))), vonmises_fisher.logpdf(xs, mu, 1000.0)
    )
