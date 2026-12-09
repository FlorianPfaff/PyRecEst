"""Regression tests for three-dimensional random-matrix filtering."""

import numpy as np
import numpy.testing as npt
import pytest

# pylint: disable=no-name-in-module,no-member
from pyrecest.backend import array
from pyrecest.filters import FactorizedGIWRandomMatrixTracker, RandomMatrixTracker


def _make_tracker(kind, state, covariance, extent, position_matrix=None):
    if kind == "factorized":
        return FactorizedGIWRandomMatrixTracker(
            array(state),
            array(covariance),
            16.0,
            array(8.0 * extent),
            kinematic_state_to_pos_matrix=position_matrix,
            extent_transition_dof=40.0,
            measurement_spread_factor=0.2,
        )
    tracker = RandomMatrixTracker(
        array(state),
        array(covariance),
        array(extent),
        kinematic_state_to_pos_matrix=position_matrix,
    )
    tracker.alpha = 8.0
    return tracker


def test_alpha_prediction_uses_extent_dimension_for_position_only_state():
    # The former state_dim // 2 assumption is incorrect for position-only states.
    for dim in (2, 3):
        tracker = RandomMatrixTracker(
            array(np.zeros(dim)), array(np.eye(dim)), array(np.eye(dim))
        )
        tracker.alpha = 8.0
        tracker.predict(1.0, array(np.eye(dim)), 2.0, array(np.eye(dim)))
        expected = dim + np.exp(-0.5) * (8.0 - dim)
        npt.assert_allclose(tracker.alpha, expected, rtol=2e-6)


@pytest.mark.parametrize("kind", ["simple", "factorized"])
@pytest.mark.parametrize("state_dim", [3, 6])
def test_predict_update_3d_matches_numpy_reference(kind, state_dim):
    state = np.arange(state_dim, dtype=float) / 5.0
    covariance = np.eye(state_dim) * 0.4
    extent = np.array([[4.0, 0.4, 0.3], [0.4, 2.0, -0.2], [0.3, -0.2, 1.0]])
    h = np.eye(3, state_dim)
    f = np.eye(state_dim)
    if state_dim == 6:
        f[:3, 3:] = 0.5 * np.eye(3)
    q = 0.05 * np.eye(state_dim)
    r = np.diag([0.1, 0.2, 0.3])
    tracker = _make_tracker(kind, state, covariance, extent, array(h))

    if kind == "factorized":
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        tracker.predict(
            0.5,
            array(q),
            system_matrix=array(f),
            extent_transition_matrix=array(rotation),
        )
        # Inverse-Wishart mean is transported by A X A.T.
        extent = rotation @ extent @ rotation.T
        alpha = (16.0 - 8.0) * (40.0 - 4.0) / (40.0 + 16.0 - 8.0)
        spread = 0.2
        npt.assert_allclose(tracker.extent_dof, alpha + 8.0, rtol=2e-6)
    else:
        tracker.predict(0.5, array(q), 2.0, array(f))
        alpha = 3.0 + np.exp(-0.25) * (8.0 - 3.0)
        spread = 1.0
        npt.assert_allclose(tracker.alpha, alpha, rtol=2e-6)

    state = f @ state
    covariance = f @ covariance @ f.T + q
    npt.assert_allclose(tracker.kinematic_state, state, atol=2e-6)
    npt.assert_allclose(tracker.covariance, covariance, atol=2e-6)
    npt.assert_allclose(tracker.extent, extent, atol=2e-6)

    # Six non-coplanar detections with nonzero centroid innovation.
    measurements = (h @ state)[:, None] + np.array(
        [
            [1.7, -1.1, 0.2, 0.4, 0.3, 0.1],
            [0.2, 0.1, 1.1, -0.7, 0.2, -0.1],
            [-0.1, 0.1, 0.2, -0.2, 0.8, -0.6],
        ]
    )
    count = measurements.shape[1]
    centroid = measurements.mean(axis=1)
    centered = measurements - centroid[:, None]
    innovation = centroid - h @ state
    y = spread * extent + r
    s = h @ covariance @ h.T + y / count
    gain = np.linalg.solve(s, h @ covariance).T
    lx = np.linalg.cholesky(extent)
    a = lx @ np.linalg.inv(np.linalg.cholesky(s))
    c = lx @ np.linalg.inv(np.linalg.cholesky(y))
    expected_extent = (
        alpha * extent
        + a @ np.outer(innovation, innovation) @ a.T
        + c @ centered @ centered.T @ c.T
    ) / (alpha + count)

    tracker.update(array(measurements), array(h), array(r))
    npt.assert_allclose(tracker.kinematic_state, state + gain @ innovation, atol=2e-6)
    npt.assert_allclose(tracker.covariance, covariance - gain @ s @ gain.T, atol=2e-6)
    npt.assert_allclose(tracker.extent, expected_extent, atol=2e-6)
    npt.assert_allclose(tracker.extent, tracker.extent.T, atol=2e-6)
    assert np.all(np.linalg.eigvalsh(np.asarray(tracker.extent)) > 0.0)
    if kind == "factorized":
        npt.assert_allclose(tracker.extent_dof, alpha + count + 8.0, rtol=2e-6)
    else:
        npt.assert_allclose(tracker.alpha, alpha + count, rtol=2e-6)


@pytest.mark.parametrize("kind", ["simple", "factorized"])
@pytest.mark.parametrize("state_dim", [3, 6])
def test_surface_points_3d_on_quadratic_boundary(kind, state_dim):
    state = np.arange(state_dim, dtype=float) + 1.0
    extent = np.array([[4.0, 0.5, 0.3], [0.5, 2.0, -0.1], [0.3, -0.1, 1.0]])
    # Position-only trackers may omit H; CV trackers need a position projection.
    h = None if state_dim == 3 else array(np.eye(3, state_dim))
    tracker = _make_tracker(kind, state, np.eye(state_dim), extent, h)
    for count in (1, 37):
        points = np.asarray(tracker.get_surface_points(count, scaling_factor=1.5))
        assert points.shape == (count, 3)
        centered = points - state[:3]
        quadratic = np.sum(centered * np.linalg.solve(extent, centered.T).T, axis=1)
        npt.assert_allclose(quadratic, 1.5**2, atol=2e-6)

    with pytest.raises(ValueError, match="positive integer"):
        tracker.get_surface_points(0)
    with pytest.raises(ValueError, match="finite and positive"):
        tracker.get_surface_points(10, scaling_factor=0)


@pytest.mark.parametrize("kind", ["simple", "factorized"])
def test_surface_rejects_missing_position_projection_and_non_3d_extent(kind):
    tracker = _make_tracker(kind, np.zeros(6), np.eye(6), np.eye(3))
    with pytest.raises(ValueError, match="three-dimensional position"):
        tracker.get_surface_points(10)

    tracker = _make_tracker(kind, np.zeros(2), np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="3D extent"):
        tracker.get_surface_points(10)


@pytest.mark.parametrize("kind", ["simple", "factorized"])
def test_3d_update_checks_measurement_dimension_and_count(kind):
    tracker = _make_tracker(kind, np.zeros(3), np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="measurement dimension"):
        tracker.update(array(np.zeros((2, 4))), array(np.eye(2, 3)), array(np.eye(2)))
    with pytest.raises(ValueError, match="Too few measurements"):
        tracker.update(array(np.zeros((3, 3))), array(np.eye(3)), array(np.eye(3)))
