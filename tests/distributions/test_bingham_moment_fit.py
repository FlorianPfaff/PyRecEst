"""Numerical contracts for Bingham moment inversion and SO(3) composition."""

import numpy as np
import pytest
from pyrecest.backend import array, to_numpy
from pyrecest.distributions import BinghamDistribution, SO3BinghamDistribution
from pyrecest.distributions.hypersphere_subset import bingham_distribution
from scipy.special import hyp1f1


@pytest.mark.parametrize(
    "weights",
    [
        [0.25, 0.75],
        [0.4999999, 0.5000001],
        [0.0001, 0.9999],
        [0.2, 0.2, 0.6],
        [1e-6, 1e-6, 0.999998],
        [0.15, 0.425, 0.425],
        [0.25] * 4,
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.1, 0.1, 0.7],
        [1e-6, 1e-6, 1e-6, 0.999997],
        [0.1, 0.100001, 0.100002, 0.699997],
    ],
)
def test_fit_reproduces_rotated_scatter_matrix(weights):
    n = len(weights)
    basis, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((n, n)))
    target = (basis * weights) @ basis.T
    fitted = BinghamDistribution.fit_to_moment(array(3 * target))
    np.testing.assert_allclose(to_numpy(fitted.moment()), target, atol=1e-10, rtol=0)


@pytest.mark.parametrize("area,n", [(2 * np.pi, 2), (4 * np.pi, 3), (2 * np.pi**2, 4)])
def test_concentrated_normalizer_matches_axially_symmetric_integral(area, n):
    # On a uniform sphere the squared distance to the final axis is
    # Beta((n - 1) / 2, 1 / 2). Its Laplace transform gives the integral.
    concentration = 1e6
    z = array([-concentration] * (n - 1) + [0.0])
    expected = area * hyp1f1((n - 1) / 2, n / 2, -concentration)
    np.testing.assert_allclose(
        BinghamDistribution.calculate_F(z), expected, atol=0, rtol=1e-8
    )


def test_large_unnormalized_scatter_has_finite_moments():
    fitted = BinghamDistribution.fit_to_moment(array(np.diag([5e307, 1e308, 1e308])))
    np.testing.assert_allclose(to_numpy(fitted.moment()), np.diag([0.2, 0.4, 0.4]))


@pytest.mark.parametrize("invalid", [np.zeros((2, 2, 1)), np.diag([1.0, np.inf])])
def test_invalid_scatter_fails_before_fit(invalid):
    with pytest.raises(ValueError, match="scatter matrix"):
        BinghamDistribution.fit_to_moment(array(invalid))


@pytest.mark.parametrize("n", [1, 5])
def test_unsupported_dimensions_fail_even_for_uniform_moments(n):
    with pytest.raises(NotImplementedError, match="ambient dimensions"):
        BinghamDistribution.fit_to_moment(array(np.eye(n)))
    with pytest.raises(NotImplementedError, match="ambient dimensions"):
        BinghamDistribution.calculate_F(array(np.zeros(n)))


def test_moment_weights_match_basis_precision():
    basis = array(np.eye(3, dtype=np.float32))
    fitted = BinghamDistribution(array([-1.0, -0.5, 0.0]), basis)
    assert fitted.dF.dtype == basis.dtype
    np.testing.assert_allclose(np.trace(to_numpy(fitted.moment())), 1.0, atol=1e-6)


def test_so3_composition_reproduces_axially_symmetric_moments():
    identity = array([0.0, 0.0, 0.0, 1.0])
    left = SO3BinghamDistribution.from_mode_and_concentration(identity, 2.0)
    right = SO3BinghamDistribution.from_mode_and_concentration(identity, 3.0)
    # The scalar part of the product is w1*w2 - v1.v2. The cross terms
    # vanish by symmetry, and the three vector components have equal variance.
    scalar = np.diag(to_numpy(left.moment())) @ np.diag(to_numpy(right.moment()))
    expected = np.diag([(1 - scalar) / 3] * 3 + [scalar])
    result = left.compose(right)
    np.testing.assert_allclose(to_numpy(result.moment()), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("status", [1, 5])
def test_fit_rejects_bad_solution_even_if_solver_reports_success(monkeypatch, status):
    def stalled_solver(func, initial, **kwargs):
        trial = np.zeros_like(initial)
        return trial, {"fvec": func(trial)}, status, "test solver"

    monkeypatch.setattr(bingham_distribution, "fsolve", stalled_solver)
    with pytest.raises(RuntimeError, match="Bingham moment"):
        BinghamDistribution.fit_to_moment(array([[0.2, 0.0], [0.0, 0.8]]))
