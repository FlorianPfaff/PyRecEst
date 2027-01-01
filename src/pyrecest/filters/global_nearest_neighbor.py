# pylint: disable=redefined-builtin,no-name-in-module,no-member,duplicate-code
import builtins
import warnings

import numpy as np
from pyrecest.backend import (
    all,
    any,
    asarray,
    empty,
    full,
    linalg,
    repeat,
    squeeze,
    stack,
    where,
)
from pyrecest.utils.assignment import min_cost_max_cardinality_assignment
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2

from .abstract_nearest_neighbor_tracker import AbstractNearestNeighborTracker

_INVALID_PAIRWISE_COST_SCALAR_TYPES = (
    type(None),
    bool,
    np.bool_,
    str,
    bytes,
    bytearray,
    np.str_,
    np.bytes_,
    complex,
    np.complexfloating,
    np.datetime64,
    np.timedelta64,
)
_REJECTED_PAIRWISE_COST_DTYPE_KINDS = frozenset({"b", "c", "S", "U", "M", "m"})


class GlobalNearestNeighbor(AbstractNearestNeighborTracker):
    """Global nearest-neighbor tracker for linear/Gaussian multitarget tracking.

    Besides the built-in geometric association costs, this implementation can
    optionally fuse an externally computed ``pairwise_cost_matrix`` of shape
    ``(n_targets, n_meas)``. This is useful for domains such as longitudinal
    calcium-imaging cell tracking where association should depend on arbitrary
    pairwise cues like ROI overlap, footprint correlation, or appearance
    embeddings in addition to centroid distance.

    Set ``association_param["maximize_cardinality"]`` to ``True`` when the
    association step should keep as many gated track/measurement pairs as
    possible before minimizing assignment cost. This matches frame-to-frame
    object linking use cases where track birth/death is handled outside the
    GNN update.
    """

    def __init__(
        self,
        initial_prior=None,
        association_param=None,
        log_prior_estimates=True,
        log_posterior_estimates=True,
    ):
        default_association_param = {
            "distance_metric_pos": "Mahalanobis",
            "square_dist": True,
            "max_new_tracks": 10,
            "gating_distance_threshold": chi2.ppf(0.999, 2),
            "pairwise_cost_weight": 1.0,
            "maximize_cardinality": False,
        }
        user_association_param = association_param
        if association_param is None:
            association_param = default_association_param
        else:
            association_param = {
                **default_association_param,
                **association_param,
            }

        # A chi-square quantile thresholds the squared Mahalanobis distance. If
        # callers request unsquared distances without overriding the gate, use
        # the corresponding Mahalanobis-distance threshold instead.
        if not association_param["square_dist"] and (
            user_association_param is None
            or "gating_distance_threshold" not in user_association_param
        ):
            association_param["gating_distance_threshold"] = float(
                np.sqrt(association_param["gating_distance_threshold"])
            )

        super().__init__(
            initial_prior,
            association_param,
            log_prior_estimates=log_prior_estimates,
            log_posterior_estimates=log_posterior_estimates,
        )

    @staticmethod
    def _validate_pairwise_cost_matrix(pairwise_cost_matrix, n_targets, n_meas):
        if pairwise_cost_matrix is None:
            return None
        try:
            raw_pairwise_cost_matrix = np.asarray(pairwise_cost_matrix)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "pairwise_cost_matrix must contain real numeric costs."
            ) from exc
        if raw_pairwise_cost_matrix.dtype.kind in _REJECTED_PAIRWISE_COST_DTYPE_KINDS:
            raise ValueError("pairwise_cost_matrix must contain real numeric costs.")

        inspect_scalar_types = raw_pairwise_cost_matrix.dtype.kind == "O" or isinstance(
            pairwise_cost_matrix, (list, tuple)
        )
        if inspect_scalar_types:
            try:
                object_pairwise_cost_matrix = np.asarray(
                    pairwise_cost_matrix, dtype=object
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "pairwise_cost_matrix must contain real numeric costs."
                ) from exc
            if builtins.any(
                isinstance(value, _INVALID_PAIRWISE_COST_SCALAR_TYPES)
                for value in object_pairwise_cost_matrix.reshape(-1)
            ):
                raise ValueError(
                    "pairwise_cost_matrix must contain real numeric costs."
                )
        try:
            pairwise_cost_matrix = asarray(raw_pairwise_cost_matrix, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "pairwise_cost_matrix must contain real numeric costs."
            ) from exc
        if pairwise_cost_matrix.shape != (n_targets, n_meas):
            raise ValueError(
                "pairwise_cost_matrix must have shape "
                f"({n_targets}, {n_meas}), got {pairwise_cost_matrix.shape}."
            )
        pairwise_cost_values = np.asarray(pairwise_cost_matrix, dtype=float)
        if np.any(np.isnan(pairwise_cost_values)) or np.any(
            np.isneginf(pairwise_cost_values)
        ):
            raise ValueError(
                "pairwise_cost_matrix may only contain finite values or positive infinity."
            )
        return pairwise_cost_matrix

    @staticmethod
    def _validate_pairwise_cost_weight(pairwise_cost_weight):
        error_message = (
            "pairwise_cost_weight must be a finite non-negative real scalar."
        )
        if np.ma.is_masked(pairwise_cost_weight):
            raise ValueError(error_message)
        try:
            raw_weight = np.asarray(pairwise_cost_weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error_message) from exc
        if (
            raw_weight.shape != ()
            or raw_weight.dtype.kind in _REJECTED_PAIRWISE_COST_DTYPE_KINDS
        ):
            raise ValueError(error_message)
        scalar = raw_weight.item()
        if isinstance(scalar, _INVALID_PAIRWISE_COST_SCALAR_TYPES):
            raise ValueError(error_message)
        try:
            weight = float(scalar)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(error_message) from exc
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(error_message)
        return weight

    def _apply_pairwise_cost_matrix(self, dists, pairwise_cost_matrix):
        if pairwise_cost_matrix is None:
            return dists
        pairwise_cost_weight = self._validate_pairwise_cost_weight(
            self.association_param.get("pairwise_cost_weight", 1.0)
        )
        if pairwise_cost_weight == 0.0:
            return dists
        return dists + pairwise_cost_weight * pairwise_cost_matrix

    # pylint: disable=too-many-locals,too-many-positional-arguments
    def find_association(
        self,
        measurements,
        measurement_matrix,
        cov_mats_meas,
        warn_on_no_meas_for_track=True,
        pairwise_cost_matrix=None,
    ):
        """Find the minimum-cost measurement-to-track assignment.

        Parameters
        ----------
        measurements : array-like, shape (dim_meas, n_meas)
            Measurements for the current update step.
        measurement_matrix : array-like
            Linear measurement model.
        cov_mats_meas : array-like
            Measurement covariance matrix or per-measurement covariance tensor.
        warn_on_no_meas_for_track : bool, optional
            Whether to emit a warning when a track remains unassigned.
        pairwise_cost_matrix : array-like, optional
            Additional target/measurement association costs of shape
            ``(n_targets, n_meas)``. These costs are added to the geometric cost
            matrix before running the Hungarian algorithm.
        """
        measurements = asarray(measurements, dtype=float)
        measurement_matrix = asarray(measurement_matrix, dtype=float)
        cov_mats_meas = asarray(cov_mats_meas, dtype=float)

        if measurements.ndim != 2:
            raise ValueError("measurements must have shape (dim_meas, n_meas).")
        if measurement_matrix.ndim != 2:
            raise ValueError("measurement_matrix must be a 2D matrix.")

        n_targets = len(self.filter_bank)
        n_meas = measurements.shape[1]
        dim_meas = measurements.shape[0]

        if measurement_matrix.shape[0] != dim_meas:
            raise ValueError(
                "Dimensions of measurement matrix must match measurement dimensions."
            )
        if n_targets > 0:
            self._validate_measurement_update_inputs(
                measurements,
                measurement_matrix,
                self.filter_bank[0].get_point_estimate().shape[0],
            )

        valid_shared_covariance = cov_mats_meas.shape == (dim_meas, dim_meas)
        valid_per_measurement_covariances = cov_mats_meas.shape == (
            dim_meas,
            dim_meas,
            n_meas,
        )
        if not (valid_shared_covariance or valid_per_measurement_covariances):
            raise ValueError(
                "cov_mats_meas must have shape "
                f"({dim_meas}, {dim_meas}) or "
                f"({dim_meas}, {dim_meas}, {n_meas}), got {cov_mats_meas.shape}."
            )

        pairwise_cost_matrix = self._validate_pairwise_cost_matrix(
            pairwise_cost_matrix, n_targets, n_meas
        )
        if n_targets == 0:
            return np.empty(0, dtype=int)
        if n_meas == 0:
            association = np.full(n_targets, n_meas, dtype=int)
            if warn_on_no_meas_for_track:
                warnings.warn(
                    "GNN: No measurement was within gating threshold for at least one target.",
                    stacklevel=2,
                )
            return association

        all_gaussians = [filter.filter_state for filter in self.filter_bank]
        all_means_prior = stack([gaussian.mu for gaussian in all_gaussians], axis=1)
        all_cov_mats_prior = stack([gaussian.C for gaussian in all_gaussians], axis=2)

        if self.association_param["distance_metric_pos"].lower() == "euclidean":
            dists = cdist(
                measurements.T, (measurement_matrix @ all_means_prior).T, "euclidean"
            ).T
        elif self.association_param["distance_metric_pos"].lower() == "mahalanobis":
            dists = empty((n_targets, n_meas))

            all_cov_mat_state_equal = all(
                all_cov_mats_prior
                == repeat(
                    all_cov_mats_prior[:, :, 0][:, :, None],
                    all_cov_mats_prior.shape[2],
                    axis=2,
                )
            )
            all_cov_mat_meas_equal = cov_mats_meas.ndim == 2 or all(
                cov_mats_meas
                == repeat(
                    cov_mats_meas[:, :, 0][:, :, None],
                    cov_mats_meas.shape[2],
                    axis=2,
                )
            )

            if all_cov_mat_meas_equal and all_cov_mat_state_equal:
                shared_cov_mats_meas = (
                    cov_mats_meas if cov_mats_meas.ndim == 2 else cov_mats_meas[:, :, 0]
                )
                curr_cov_mahalanobis = (
                    measurement_matrix
                    @ all_cov_mats_prior[:, :, 0]
                    @ measurement_matrix.T
                    + shared_cov_mats_meas
                )
                dists = cdist(
                    (measurement_matrix @ all_means_prior).T,
                    measurements.T,
                    "mahalanobis",
                    VI=linalg.inv(curr_cov_mahalanobis),
                )
            elif all_cov_mat_meas_equal:
                shared_cov_mats_meas = (
                    cov_mats_meas if cov_mats_meas.ndim == 2 else cov_mats_meas[:, :, 0]
                )
                all_mats_mahalanobis = empty(
                    (
                        measurements.shape[0],
                        measurements.shape[0],
                        all_cov_mats_prior.shape[2],
                    )
                )
                for i in range(all_cov_mats_prior.shape[2]):
                    all_mats_mahalanobis[:, :, i] = (
                        measurement_matrix
                        @ all_cov_mats_prior[:, :, i]
                        @ measurement_matrix.T
                        + shared_cov_mats_meas
                    )
                for i in range(n_targets):
                    dists[i, :] = cdist(
                        (measurement_matrix @ all_means_prior[:, i])[None, :],
                        measurements.T,
                        "mahalanobis",
                        VI=linalg.inv(all_mats_mahalanobis[:, :, i]),
                    )
            else:
                for i in range(n_targets):
                    for j in range(n_meas):
                        curr_cov_mahalanobis = (
                            measurement_matrix
                            @ all_cov_mats_prior[:, :, i]
                            @ measurement_matrix.T
                            + cov_mats_meas[:, :, j]
                        )
                        dists[i, j] = squeeze(
                            cdist(
                                (measurement_matrix @ all_means_prior[:, i])[None, :],
                                measurements[:, j][None, :],
                                "mahalanobis",
                                VI=linalg.inv(curr_cov_mahalanobis),
                            )
                        )
        else:
            raise ValueError("Association scheme not recognized")

        if self.association_param.get("square_dist", False):
            dists = dists * dists

        # Apply the geometric gate before auxiliary costs so a negative reward
        # cannot make an otherwise impossible track/measurement pair eligible.
        dists = where(
            dists <= self.association_param["gating_distance_threshold"],
            dists,
            float("inf"),
        )
        dists = self._apply_pairwise_cost_matrix(dists, pairwise_cost_matrix)

        if self.association_param.get("maximize_cardinality", False):
            # Geometric feasibility was fixed by the gate above. Auxiliary finite
            # costs rank feasible edges but must not remove them from the graph.
            assignment_result = min_cost_max_cardinality_assignment(dists)
            association = assignment_result["assignment"]
            association = where(association < 0, n_meas, association)
        else:
            # Give every target a dummy option so the gate remains a hard constraint.
            n_dummy_assignments = max(
                n_targets, self.association_param["max_new_tracks"]
            )
            association_matrix = full(
                (n_targets, n_meas + n_dummy_assignments),
                self.association_param["gating_distance_threshold"],
                dtype=float,  # Preserve fractional costs and infinity for integer gates.
            )
            association_matrix[:, :n_meas] = dists

            # Rectangular assignment leaves unused measurements unassigned naturally.
            row_ind, col_ind = linear_sum_assignment(association_matrix)
            association = np.full(n_targets, n_meas, dtype=int)
            association[row_ind] = np.where(col_ind < n_meas, col_ind, n_meas)

        if warn_on_no_meas_for_track and any(association >= n_meas):
            warnings.warn(
                "GNN: No measurement was within gating threshold for at least one target.",
                stacklevel=2,
            )

        return association

    def update_linear(
        self,
        measurements,
        measurement_matrix,
        covMatsMeas,
        pairwise_cost_matrix=None,
    ):
        """Update the tracker with an optional additional association cost matrix."""
        self._require_numpy_backend("update_linear")
        if len(self.filter_bank) == 0:
            warnings.warn("Currently, there are zero targets")
            return

        measurements = asarray(measurements, dtype=float)
        measurement_matrix = asarray(measurement_matrix, dtype=float)
        covMatsMeas = asarray(covMatsMeas, dtype=float)

        self._validate_measurement_update_inputs(
            measurements,
            measurement_matrix,
            self.filter_bank[0].get_point_estimate().shape[0],
        )
        association = self.find_association(
            measurements,
            measurement_matrix,
            covMatsMeas,
            pairwise_cost_matrix=pairwise_cost_matrix,
        )
        currMeasCov = covMatsMeas
        for i in range(self.get_number_of_targets()):
            if association[i] < measurements.shape[1]:
                if covMatsMeas.ndim != 2:
                    currMeasCov = covMatsMeas[:, :, association[i]]
                self.filter_bank[i].update_linear(
                    measurements[:, association[i]], measurement_matrix, currMeasCov
                )

        if self.log_posterior_estimates:
            self.store_posterior_estimates()
