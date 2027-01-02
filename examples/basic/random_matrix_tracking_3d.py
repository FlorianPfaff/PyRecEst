"""Track a single 3D ellipsoid with a factorized GIW random-matrix filter.

The state is [px, py, pz, vx, vy, vz] in meters and meters/second.
Detections are columns of a (3, N) array. The deterministic detections
represent one associated scan; there is no clutter or association model.
"""

# pylint: disable=no-name-in-module,no-member
from pyrecest.backend import array, diag, eye
from pyrecest.filters import FactorizedGIWRandomMatrixTracker


def run_tracker():
    """Run a short 3D constant-velocity sequence and return the tracker."""
    h = array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    f = array(
        [
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    tracker = FactorizedGIWRandomMatrixTracker(
        array([0.0, 0.0, 0.0, 1.0, 0.5, 0.2]),
        eye(6),
        16.0,
        8.0 * diag(array([9.0, 4.0, 1.0])),
        kinematic_state_to_pos_matrix=h,
        measurement_spread_factor=0.2,
    )
    offsets = array(
        [
            [1.5, -1.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, -0.5],
        ]
    )
    for step in range(1, 5):
        tracker.predict(1.0, 0.01 * eye(6), system_matrix=f)
        center = step * array([1.0, 0.5, 0.2])
        tracker.update(center[:, None] + offsets, h, 0.05 * eye(3))
    return tracker


if __name__ == "__main__":
    estimate = run_tracker()
    print("Estimated kinematic state:", estimate.get_point_estimate_kinematics())
    print("Estimated extent matrix:", estimate.extent)
    print("Surface point array shape:", estimate.get_surface_points(100).shape)
