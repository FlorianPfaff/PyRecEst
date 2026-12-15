"""Deterministic checks for the spatial MEM benchmark's extent ANEES."""

from itertools import product

import numpy as np
from benchmarks.spatial_mem import mem_3d_monte_carlo as benchmark
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from scipy.special import softmax
from scipy.stats import multivariate_normal


def _extent_vector(matrix):
    """Reference coordinate map, independent of the benchmark's svec."""
    return np.stack(
        (
            matrix[..., 0, 0],
            matrix[..., 1, 1],
            matrix[..., 2, 2],
            np.sqrt(2.0) * matrix[..., 0, 1],
            np.sqrt(2.0) * matrix[..., 0, 2],
            np.sqrt(2.0) * matrix[..., 1, 2],
        ),
        axis=-1,
    )


def _reference_moments(states, weights):
    mean = weights @ states
    centered = states - mean
    return mean, centered.T @ (weights[:, None] * centered)


def test_exact_nonlinear_scan_has_unit_posterior_averaged_nees():
    """Enumerate possible truths for a fixed scan, with no Monte Carlo tolerance."""
    angles, axes = zip(
        *[
            ((yaw, pitch, roll), scale * np.array([4.0, 2.5, 1.6]))
            for yaw, (pitch, roll), scale in product(
                range(0, 360, 60), [(-18, 13), (27, -10)], [0.88, 1.12]
            )
        ]
    )
    rotations = Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
    axes = np.asarray(axes)
    extents = rotations @ (axes[..., None] ** 2 * rotations.swapaxes(-1, -2))
    states = _extent_vector(extents)
    # Rotations alone preserve trace; two scales make all six directions testable.
    assert np.linalg.matrix_rank(states - states[0]) == 6
    scan = np.array([[1.1, -0.5, 0.3], [0.7, 0.2, -0.8], [-0.2, 0.7, 0.4]])
    spreads = extents / 5 + 0.45**2 * np.eye(3)
    # Equal prior over hypotheses, conditionally independent zero-mean returns.
    weights = softmax(
        [multivariate_normal.logpdf(scan, cov=spread).sum() for spread in spreads]
    )
    mean_ref, cov_ref = _reference_moments(states, weights)

    means, covariances = benchmark.component_extent_moments(
        rotations, axes, np.zeros((len(axes), 3, 3))
    )
    mean, cov = benchmark.mixture_moments(weights, means, covariances)
    assert_allclose(means, states, atol=1e-12)
    assert_allclose(mean, mean_ref, atol=1e-12)
    assert_allclose(cov, cov_ref, atol=1e-12)
    for factor, expected in ((1.0, 1.0), (0.5, 2.0), (2.0, 0.5)):
        scores, statuses = zip(
            *(benchmark.normalized_nees(truth - mean, factor * cov) for truth in states)
        )
        assert statuses == ("ok",) * len(states)
        assert_allclose(weights @ scores, expected, rtol=0.0, atol=2e-10)


def test_correlated_gaussian_axis_mixture_moments_match_exact_quadrature():
    """Three Hermite nodes per axis integrate the required degree-four terms."""
    rotations = Rotation.from_rotvec([[0.2, -0.3, 0.4], [-0.5, 0.2, 0.1]]).as_matrix()
    centers = np.array([[4.0, 2.5, 1.6], [3.7, 2.8, 1.9]])
    root = np.array([[0.31, 0.0, 0.0], [0.12, 0.21, 0.0], [-0.05, 0.08, 0.19]])
    mix = np.array([0.3, 0.7])
    h, hw = np.polynomial.hermite.hermgauss(3)
    nodes = np.sqrt(2.0) * np.array(list(product(h, repeat=3)))
    weights = np.array([np.prod(w) for w in product(hw / np.sqrt(np.pi), repeat=3)])
    axes = centers[:, None, :] + nodes @ root.T
    factors = rotations[:, None, :, :] * axes[:, :, None, :]
    states = _extent_vector(factors @ factors.swapaxes(-1, -2))
    means, covariances = benchmark.component_extent_moments(
        rotations, centers, np.broadcast_to(root @ root.T, (2, 3, 3))
    )
    for k in range(2):
        m, p = _reference_moments(states[k], weights)
        assert_allclose(means[k], m, atol=1e-12)
        assert_allclose(covariances[k], p, atol=1e-12)
    joint_weights = (mix[:, None] * weights).ravel()
    mean_ref, cov_ref = _reference_moments(states.reshape(-1, 6), joint_weights)
    mean, cov = benchmark.mixture_moments(mix, means, covariances)
    assert_allclose(mean, mean_ref, atol=1e-12)
    assert_allclose(cov, cov_ref, atol=1e-12)


def test_axisymmetric_spin_is_unobservable_but_tilt_changes_extent_and_scan():
    world = Rotation.from_rotvec([0.31, -0.23, 0.41]).as_matrix()
    spin, tilt = Rotation.from_rotvec([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]).as_matrix()
    axes = np.array([4.0, 2.5, 2.5])
    base = benchmark.extent(world, axes)
    assert_allclose(benchmark.extent(world @ spin, axes), base, atol=1e-12)
    assert np.linalg.norm(benchmark.extent(world @ tilt, axes) - base) > 1.0

    # An isotropic body source is unchanged in law by inverse rotation.
    # Couple the same source and sensor draws across the three poses.
    source = np.array([[0.10, -0.75], [-0.20, 0.40], [0.50, -0.15]])
    noise = np.array([[0.01, 0.06], [0.03, -0.01], [0.02, 0.05]])
    still = (world * axes) @ source + noise
    spun = ((world @ spin) * axes) @ (spin.T @ source) + noise
    tilted = ((world @ tilt) * axes) @ (tilt.T @ source) + noise
    assert_allclose(spun, still, atol=1e-12)
    assert np.linalg.norm(tilted - still) > 0.05
