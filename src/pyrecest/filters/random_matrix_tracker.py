# pylint: disable=no-name-in-module,no-member
from pyrecest.backend import (
    array,
    asarray,
    concatenate,
    cos,
    exp,
    eye,
    linalg,
    linspace,
    mean,
    pi,
    sin,
)
from pyrecest.utils.plotting import plot_ellipsoid

from ._random_matrix_geometry import ellipsoid_surface_points
from .abstract_extended_object_tracker import AbstractExtendedObjectTracker


class RandomMatrixTracker(AbstractExtendedObjectTracker):
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def __init__(
        self,
        kinematic_state,
        covariance,
        extent,
        kinematic_state_to_pos_matrix=None,
        log_prior_estimates=False,
        log_posterior_estimates=False,
        log_prior_extent=False,
        log_posterior_extent=False,
    ):
        super().__init__(
            log_prior_estimates,
            log_posterior_estimates,
            log_prior_extent,
            log_posterior_extent,
        )
        self.kinematic_state = kinematic_state  # Initial kinematic state
        self.covariance = covariance  # Initial state covariance matrix
        self.extent = extent  # Initial extent matrix
        self.alpha = 0
        self.kinematic_state_to_pos_matrix = kinematic_state_to_pos_matrix

    def get_point_estimate(self):
        # Combines the kinematic state and flattened extent matrix into one vector
        return concatenate([self.kinematic_state, self.extent.flatten()])

    def get_point_estimate_kinematics(self):
        # Returns just the kinematic state
        return self.kinematic_state

    def get_point_estimate_extent(self, flatten_matrix=False):
        # Returns just the extent matrix
        if flatten_matrix:
            return self.extent.flatten()
        return self.extent

    def predict(self, dt, Cw, tau, system_matrix):
        F = system_matrix
        x_rows = self.kinematic_state.shape[0]
        y_rows = self.extent.shape[0]

        Cw = asarray(Cw)
        if Cw.shape in ((), (1,)):
            Cw = Cw * eye(x_rows)

        self.kinematic_state = F @ self.kinematic_state
        self.covariance = F @ self.covariance @ F.T + Cw

        self.alpha = y_rows + exp(-dt / tau) * (self.alpha - y_rows)

    # pylint: disable=too-many-locals
    def update(self, measurements, meas_mat, meas_noise_cov):
        if self.kinematic_state_to_pos_matrix is None:
            # Usually, the measurement matrix is mapping the kinematic state to the position.
            self.kinematic_state_to_pos_matrix = meas_mat

        Cv = meas_noise_cov
        ys = measurements
        H = meas_mat

        y_rows, y_cols = ys.shape
        if y_rows != self.extent.shape[0]:
            raise ValueError("measurement dimension must match extent dimension.")
        if y_cols < y_rows + 1:
            raise ValueError("Too few measurements.")

        y_ = mean(ys, axis=1, keepdims=True)
        ys_demean = ys - y_
        Y_ = ys_demean @ ys_demean.T

        Hx = H @ self.kinematic_state

        Y = self.extent + Cv
        S = H @ self.covariance @ H.T + Y / y_cols
        K = self.covariance @ linalg.solve(S, H).T
        innovation = y_.flatten() - Hx
        self.kinematic_state = self.kinematic_state + K @ innovation
        self.covariance = self.covariance - K @ S @ K.T

        Xsqrt = linalg.cholesky(self.extent)
        Ssqrt = linalg.cholesky(S)
        Ysqrt = linalg.cholesky(Y)

        Nsqrt = Xsqrt @ linalg.solve(Ssqrt, innovation.reshape(-1, 1))
        N = Nsqrt @ Nsqrt.T
        XYsqrt = linalg.solve(Ysqrt.T, Xsqrt.T).T

        self.extent = (self.alpha * self.extent + N + XYsqrt @ Y_ @ XYsqrt.T) / (
            self.alpha + y_cols
        )

        self.alpha = self.alpha + y_cols

    def plot_point_estimate(self, scaling_factor=1, color=(0, 0.4470, 0.7410)):
        if self.kinematic_state_to_pos_matrix is None:
            raise ValueError("""No kinematic_state_to_pos_matrix
                             matrix was set, so it is unclear what
                             the individual components of the kinematic
                             state are (position, velocity, etc.).
                             Please set it directly or perform an update step
                             before plotting.""")
        position_estimate = self.kinematic_state_to_pos_matrix @ self.kinematic_state
        plot_ellipsoid(position_estimate, self.extent, scaling_factor, color)

    def get_surface_points(self, n, scaling_factor=1.0):
        """Return n approximately uniform-direction samples on a 3D ellipsoid.

        The result has shape (n, 3). The extent is the squared-semi-axis
        matrix; scaling_factor scales the semi-axis lengths, not the center.
        """
        return ellipsoid_surface_points(
            self.kinematic_state,
            self.kinematic_state_to_pos_matrix,
            self.extent,
            n,
            scaling_factor,
        )

    def get_contour_points(self, n):
        if self.kinematic_state.shape != (2,):
            raise ValueError(
                "get_contour_points requires a two-dimensional kinematic state."
            )
        xs = linspace(0, 2 * pi, n)
        contour_points = self.kinematic_state[:, None] + self.extent @ array(
            [cos(xs), sin(xs)]
        )
        return contour_points.T
