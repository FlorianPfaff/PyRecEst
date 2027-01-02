#!/usr/bin/env python3
"""Paired Monte Carlo benchmark for PyRecEst spatial MEM and factorized GIW.

Source API checked against PyRecEst f8edd91ca53ab45e5659c9f7da5e930ff601adbd.
NumPy only. See README.md for statistical conventions and run commands.
"""

from __future__ import annotations

import os

# Set before numerical imports. Explicit shell settings take precedence.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("PYRECEST_BACKEND", "numpy")

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

SOURCE_SHA = "f8edd91ca53ab45e5659c9f7da5e930ff601adbd"
DT = 0.2
F = np.eye(6)
F[:3, 3:] = DT * np.eye(3)
H = np.eye(6)[:3]
X0 = np.array([0.0, 0.0, 0.0, 0.6, -0.25, 0.15])
P0 = np.diag([0.5**2] * 3 + [0.15**2] * 3)
QKIN = np.diag([1e-5] * 3 + [1e-6] * 3)
R_SENSOR = 0.08**2 * np.eye(3)
R0 = Rotation.from_euler("xyz", [28.0, -33.0, 41.0], degrees=True).as_matrix()
# svec is an isometry for Frobenius inner products on symmetric matrices.
II = np.array([0, 1, 2, 0, 0, 1])
JJ = np.array([0, 1, 2, 1, 2, 2])
SW = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
METHODS = ("ekf-star", "qkf", "rbpf", "giw")


@dataclass(frozen=True)
class Scenario:
    axes: tuple[float, float, float]
    prior_axis_std: tuple[float, float, float]
    prior_rot_std: float
    drift: str  # static, known, unknown
    fixed_axes: bool = False
    haar_initial: bool = False

    @property
    def shape_prior(self):
        return np.diag(
            [self.prior_rot_std**2] * 3 + list(np.square(self.prior_axis_std))
        )


SCENARIOS = {
    "static": Scenario((4.0, 2.5, 1.4), (0.6, 0.4, 0.25), 0.15, "static"),
    "known-turn": Scenario((4.0, 2.5, 1.4), (0.6, 0.4, 0.25), 0.15, "known"),
    "unknown-turn": Scenario((4.0, 2.5, 1.4), (0.6, 0.4, 0.25), 0.15, "unknown"),
    "unknown-initial": Scenario((4.0, 2.5, 1.4), (0.6, 0.4, 0.25), 0.65, "unknown"),
    "near-axisymmetric": Scenario(
        (4.0, 2.52, 2.5), (0.6, 0.25, 0.25), 0.35, "unknown", True
    ),
    "near-sphere": Scenario(
        (2.54, 2.52, 2.5), (0.25, 0.25, 0.25), 0.65, "unknown", True
    ),
    "sphere": Scenario((2.5, 2.5, 2.5), (0.25, 0.25, 0.25), 0.65, "unknown", True),
    "blind-attitude": Scenario(
        (4.0, 2.5, 1.4), (0.6, 0.4, 0.25), 0.85, "unknown", False, True
    ),
}
DEFAULT_SCENARIOS = [k for k in SCENARIOS if k not in ("sphere", "blind-attitude")]
# This is the truth process, not the tuning parameter of any filter.
TRUTH_ROT_STD = 0.012
TRUTH_AXIS_STD = 0.01


@dataclass(frozen=True)
class Variant:
    method: str
    axis_std: float | None = None  # m per sqrt(scan)
    rot_std: float | None = None  # rad per sqrt(scan)
    giw_dof: float | None = None

    @property
    def name(self):
        if self.method == "giw":
            return f"giw-n{self.giw_dof:g}"
        return f"{self.method}-a{self.axis_std:g}-r{self.rot_std:g}"


@dataclass(frozen=True)
class Trial:
    states: np.ndarray
    extents: np.ndarray
    scans: np.ndarray  # T x 3 x N (columns)
    known_world_turns: np.ndarray
    fingerprint: str
    particle_seed: int


def sym(a):
    return (a + np.swapaxes(a, -1, -2)) * 0.5


def svec(a):
    return np.asarray(a)[..., II, JJ] * SW


def extent(orientation, axes):
    factor = orientation * np.asarray(axes)[..., None, :]
    return factor @ np.swapaxes(factor, -1, -2)


def psd_root(a):
    vals, vecs = np.linalg.eigh(sym(a))
    tol = 1e-10 * max(1.0, np.max(np.abs(vals)))
    if np.min(vals) < -tol:
        raise ValueError("materially indefinite covariance/matrix")
    return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T


def spd_eig(a):
    vals = np.linalg.eigvalsh(sym(a))
    if not np.all(np.isfinite(vals)) or vals[0] <= 0.0:
        raise ValueError("extent is not positive definite")
    return vals


def gwd_squared(center_est, x_est, center_true, x_true):
    """Squared Gaussian Wasserstein/Bures distance using geometric extents."""
    # Nuclear norm of sqrt(X) sqrt(Y) is stable, even for near-identical X,Y.
    se, st = psd_root(x_est), psd_root(x_true)
    cross = np.linalg.svd(se @ st, compute_uv=False).sum()
    shape = np.trace(x_est) + np.trace(x_true) - 2 * cross
    tol = 1e-10 * max(1.0, np.trace(x_est) + np.trace(x_true))
    if shape < -tol:
        raise ValueError("materially negative squared Bures distance")
    shape = max(float(shape), 0.0)
    center = float(np.sum((center_est - center_true) ** 2))
    return center + shape, shape


def point_metrics(xhat, ehat, x, e, gap=0.05):
    """Physical errors. Only uniquely identifiable true eigenaxes get angles."""
    lhat, ltrue = spd_eig(ehat), spd_eig(e)
    g2, gs2 = gwd_squared(xhat[:3], ehat, x[:3], e)
    # Eigenvectors sorted by ascending eigenvalues, both sign-invariant.
    _, ut = np.linalg.eigh(sym(e))
    _, ue = np.linalg.eigh(sym(ehat))

    def isolated(lam):
        distances = np.abs(lam[:, None] - lam[None, :])
        np.fill_diagonal(distances, np.inf)
        return distances.min(axis=1) / lam[-1] >= gap

    mask = isolated(ltrue)
    est_mask = isolated(lhat)
    valid = mask & est_mask
    angles = np.rad2deg(np.arccos(np.clip(np.abs(np.sum(ut * ue, axis=0)), 0.0, 1.0)))
    return dict(
        gwd=np.sqrt(g2),
        gwd2=g2,
        shape_gwd=np.sqrt(gs2),
        center_error=np.linalg.norm(xhat[:3] - x[:3]),
        velocity_error=np.linalg.norm(xhat[3:] - x[3:]),
        relative_extent_error=np.linalg.norm(ehat - e) / np.linalg.norm(e),
        sorted_axis_rmse=np.sqrt(np.mean((np.sqrt(lhat) - np.sqrt(ltrue)) ** 2)),
        isolated_axis_angle_deg=float(angles[valid].mean()) if valid.any() else np.nan,
        identifiable_true_axes=int(mask.sum()),
        scored_axes=int(valid.sum()),
    )


def normalized_nees(error, cov, max_condition=1e12):
    """No jitter, pseudoinverse or eigenvalue flooring in the NEES calculation."""
    cov = sym(np.asarray(cov, dtype=float))
    error = np.asarray(error, dtype=float)
    if not np.isfinite(cov).all() or not np.isfinite(error).all():
        return np.nan, "nonfinite"
    try:
        l = np.linalg.eigvalsh(cov)
        if l[0] <= 0.0 or l[-1] / l[0] > max_condition:
            return np.nan, "singular_or_ill_conditioned"
        z = np.linalg.solve(np.linalg.cholesky(cov), error)
        return float(z @ z / len(error)), "ok"
    except np.linalg.LinAlgError:
        return np.nan, "factorization_failed"


def component_extent_moments(rotations, axes, covariances):
    """Conditional moments of svec(R diag(a**2) R.T), with Gaussian axes.

    All arguments have a leading component dimension, and R is fixed per
    component. Squared correlated Gaussian moments are exact. No sampling.
    """
    rotations, axes, covariances = map(np.asarray, (rotations, axes, covariances))
    # B[p,:,i] = svec(r_i r_i.T).
    B = rotations[:, II, :] * rotations[:, JJ, :] * SW[None, :, None]
    squared_mean = axes**2 + np.diagonal(covariances, axis1=-2, axis2=-1)
    squared_cov = (
        2 * covariances**2 + 4 * axes[:, :, None] * axes[:, None, :] * covariances
    )
    return np.einsum("pij,pj->pi", B, squared_mean), B @ squared_cov @ B.transpose(
        0, 2, 1
    )


def mixture_moments(weights, means, covariances):
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("invalid mixture weights")
    weights = weights / weights.sum()
    mean = weights @ means
    delta = means - mean
    cov = np.einsum("p,pij->ij", weights, covariances) + np.einsum(
        "p,pi,pj->ij", weights, delta, delta
    )
    return mean, sym(cov)


@lru_cache(maxsize=None)
def gh_grid(order):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    grid = np.array(list(itertools.product(range(order), repeat=3)))
    return np.sqrt(2.0) * nodes[grid], np.prod(weights[grid] / np.sqrt(np.pi), axis=1)


def gaussian_extent_moments(orientation, axes, covariance, order=9):
    """Right-tangent Gaussian mapped to physical extent by GH quadrature.

    Integrate the rotation marginal; condition axes on rotation and use
    exact squared-Gaussian conditional moments. Includes rotation-axis cross
    covariance. A singular rotation marginal is permitted here (not in NEES).
    """
    C = sym(np.asarray(covariance))
    # Check full covariance for material indefiniteness, without altering it.
    psd_root(C)
    Cr = C[:3, :3]
    coupling = C[3:, :3] @ np.linalg.pinv(Cr, hermitian=True, rcond=1e-12)
    conditional = sym(C[3:, 3:] - coupling @ C[:3, 3:])
    root = psd_root(conditional)
    conditional = root @ root.T  # removes only roundoff-level negatives
    grid, weights = gh_grid(order)
    draws = grid @ psd_root(Cr).T
    rotations = np.asarray(orientation) @ Rotation.from_rotvec(draws).as_matrix()
    axis_means = np.asarray(axes) + draws @ coupling.T
    axis_covs = np.broadcast_to(conditional, (len(draws), 3, 3))
    means, covs = component_extent_moments(rotations, axis_means, axis_covs)
    return mixture_moments(weights, means, covs)


def checked_gaussian_extent_moments(orientation, axes, covariance, order, tol=0.01):
    """Refine GH integration until mean and covariance agree in whitened units.

    This is numerical convergence, not proof that the tangent-Gaussian
    posterior approximation is correct. Return high-order moments plus order
    and change. Refuse unconverged values rather than hide a NEES artefact.
    """
    m, c = gaussian_extent_moments(orientation, axes, covariance, order)
    max_order = max(order + 4, 17)
    change = np.inf
    while order + 2 <= max_order:
        m2, c2 = gaussian_extent_moments(orientation, axes, covariance, order + 2)
        # If covariance is singular, let the NEES scorer record that status.
        try:
            L = np.linalg.cholesky(c2)
        except np.linalg.LinAlgError:
            return m2, c2, order + 2, np.nan, True
        dm = np.linalg.solve(L, m2 - m)
        dc = np.linalg.solve(L, c2 - c)
        dc = np.linalg.solve(L, dc.T).T
        change = max(
            float(np.linalg.norm(dm)),
            float(np.max(np.abs(np.linalg.eigvalsh(sym(dc))))),
        )
        if change <= tol:
            return m2, c2, order + 2, change, True
        m, c, order = m2, c2, order + 2
    return m, c, order, change, False


def gaussian_diagnostics(error, cov, nees):
    """Gaussian-reference ellipsoid coverage and moment-based log score."""
    if not np.isfinite(nees):
        return np.nan, np.nan
    k = len(error)
    _, logdet = np.linalg.slogdet(sym(cov))
    return float(k * nees <= chi2.ppf(0.95, k)), 0.5 * (
        k * np.log(2 * np.pi) + logdet + k * nees
    )


def giw_extent_moments(mean_extent, v):
    """Exact first/second IW moments in PyRecEst's v convention.

    Standard IW nu = v-d-1, d=3; k=nu-d-1=v-8. Finite covariance
    requires k>2 (v>10). See README for the component formula.
    """
    M = np.asarray(mean_extent)
    k = float(v) - 8.0
    m = svec(M)
    if k <= 2.0:
        return m, None
    a, b = II[:, None], JJ[:, None]
    c, d = II[None, :], JJ[None, :]
    cov = (2 * M[a, b] * M[c, d] + k * (M[a, c] * M[b, d] + M[a, d] * M[b, c])) / (
        (k + 1) * (k - 2)
    )
    return m, sym(cov * SW[:, None] * SW[None, :])


def unsvec(s):
    m = np.zeros((3, 3))
    m[II, JJ] = np.asarray(s) / SW
    m[JJ, II] = m[II, JJ]
    return m


def matched_giw_prior(scenario, order):
    """Match prior physical mean and total svec variance, not all moments."""
    m, c, _, _, converged = checked_gaussian_extent_moments(
        R0, scenario.axes, scenario.shape_prior, order
    )
    if not converged:
        raise ValueError("initial extent quadrature did not converge")
    M = unsvec(m)
    target = np.trace(c)
    # Exact IW covariance trace decreases monotonically from infinity to zero.
    lo, hi = 10.0 + 1e-8, 100.0
    while np.trace(giw_extent_moments(M, hi)[1]) > target:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if np.trace(giw_extent_moments(M, mid)[1]) > target:
            lo = mid
        else:
            hi = mid
    v = (lo + hi) / 2.0
    return v, (v - 8.0) * M


def sample_unit_ball(rng, count):
    directions = rng.normal(size=(3, count))
    directions /= np.linalg.norm(directions, axis=0)
    return directions * rng.uniform(size=count) ** (1.0 / 3.0)


def world_drift(scenario, step):
    if scenario.drift == "static":
        return np.eye(3)
    if scenario.drift == "known":
        rv = [0.012, -0.009, 0.014]
    else:
        # A piecewise-changing unobserved rotation, in fixed world coordinates.
        rv = ([0.065, -0.045, 0.05], [-0.04, 0.075, 0.035], [0.055, 0.025, -0.08])[
            (step // 15) % 3
        ]
    return Rotation.from_rotvec(rv).as_matrix()


def simulate(scenario_name, seed, trial_index, steps, count, source="uniform"):
    scenario = SCENARIOS[scenario_name]
    # Stable scenario indices (not Python's process-dependent string hash).
    seq = np.random.SeedSequence(
        [seed, list(SCENARIOS).index(scenario_name), trial_index]
    )
    s_init, s_dynamics, s_measure, s_particles = seq.spawn(4)
    init, dynamics, measure = map(
        np.random.default_rng, (s_init, s_dynamics, s_measure)
    )
    x = X0 + init.multivariate_normal(np.zeros(6), P0)
    dr = init.normal(size=3) * scenario.prior_rot_std
    orientation = (
        Rotation.random(random_state=init).as_matrix()
        if scenario.haar_initial
        else R0 @ Rotation.from_rotvec(dr).as_matrix()
    )
    axis_draw = init.normal(size=3) * scenario.prior_axis_std
    axes = np.array(scenario.axes) + (0.0 if scenario.fixed_axes else axis_draw)
    # Rare non-positive Gaussian draws are rejected. Symmetric scenarios fix axes.
    while np.any(axes <= 0.05):
        axes = np.array(scenario.axes) + init.normal(size=3) * scenario.prior_axis_std
    xs, extents, scans, known = [], [], [], []
    for step in range(steps):
        x = F @ x + dynamics.multivariate_normal(np.zeros(6), QKIN)
        W = world_drift(scenario, step)
        orientation = (
            W
            @ orientation
            @ Rotation.from_rotvec(dynamics.normal(size=3) * TRUTH_ROT_STD).as_matrix()
        )
        da = dynamics.normal(size=3) * TRUTH_AXIS_STD
        if not scenario.fixed_axes:
            axes = np.maximum(axes + da, 0.05)
        E = extent(orientation, axes)
        if source == "uniform":
            h = sample_unit_ball(measure, count)
        elif source == "gaussian":
            h = measure.normal(size=(3, count)) / np.sqrt(5.0)
        else:
            raise ValueError(f"unknown source: {source}")
        z = x[:3, None] + orientation @ (axes[:, None] * h)
        z += measure.multivariate_normal(np.zeros(3), R_SENSOR, size=count).T
        xs.append(x.copy())
        extents.append(E)
        scans.append(z)
        known.append(W if scenario.drift == "known" else np.eye(3))
    arrays = [
        np.ascontiguousarray(a, dtype=np.float64) for a in (xs, extents, scans, known)
    ]
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.astype("<f8", copy=False).tobytes())
        a.flags.writeable = False
    return Trial(
        *arrays,
        digest.hexdigest(),
        int(s_particles.generate_state(1, dtype=np.uint64)[0]),
    )


def observe_rbpf_resampling(base):
    """Benchmark adapter for the pinned RBPF; leave its recursion unchanged."""

    class ObservedRBPF(base):
        pre_resample = None

        def update(self, *args, **kwargs):
            self.pre_resample = None
            return super().update(*args, **kwargs)

        def _resampled_state(self, weights, axes, axis_covariances):
            # In the pinned implementation these arrays are not mutated:
            # systematic resampling returns separate indexed arrays. Retain the
            # weighted cloud for scoring outside the predict/update timer.
            sample = (weights, self.rotations, axes, axis_covariances)
            result = super()._resampled_state(weights, axes, axis_covariances)
            self.pre_resample = sample
            return result

    return ObservedRBPF


def load_trackers():
    from pyrecest import backend

    if backend.__backend_name__ != "numpy":
        raise RuntimeError("Set PYRECEST_BACKEND=numpy before importing PyRecEst")
    from pyrecest.filters import (
        FactorizedGIWRandomMatrixTracker,
        MEMEKFStar3DTracker,
        MEMQKF3DTracker,
        MEMRBPF3DTracker,
    )

    return dict(
        zip(
            METHODS,
            (
                MEMEKFStar3DTracker,
                MEMQKF3DTracker,
                observe_rbpf_resampling(MEMRBPF3DTracker),
                FactorizedGIWRandomMatrixTracker,
            ),
        )
    )


def make_tracker(classes, variant, scenario, trial, particles, order):
    cls = classes[variant.method]
    if variant.method == "giw":
        v, scale = matched_giw_prior(scenario, order)
        return cls(
            X0.copy(),
            P0.copy(),
            v,
            scale,
            kinematic_state_to_pos_matrix=H.copy(),
            measurement_spread_factor=0.2,
            extent_transition_dof=variant.giw_dof,
        )
    extra = (
        dict(n_particles=particles, rng=trial.particle_seed)
        if variant.method == "rbpf"
        else {}
    )
    return cls(
        kinematic_state=X0.copy(),
        covariance=P0.copy(),
        orientation=R0.copy(),
        semi_axes=np.array(scenario.axes),
        shape_covariance=scenario.shape_prior,
        **extra,
    )


def predict(tracker, variant, W):
    if variant.method == "giw":
        tracker.predict(
            DT,
            QKIN.copy(),
            system_matrix=F.copy(),
            extent_transition_matrix=W.copy(),
            extent_transition_dof=variant.giw_dof,
        )
        return
    # Known *world* rotation is applied identically to physical extents.
    # For EKF/QKF the right-body tangent covariance is unchanged under a
    # deterministic left rotation. For RBPF left-multiply every particle.
    # These are source-inspected public attributes; never access true attitude.
    if not np.array_equal(W, np.eye(3)):
        if variant.method == "rbpf":
            tracker.rotations = W @ tracker.rotations
        else:
            tracker.orientation = W @ tracker.orientation
    q = np.diag([variant.rot_std**2] * 3 + [variant.axis_std**2] * 3)
    tracker.predict_linear(F.copy(), sys_noise=QKIN.copy(), shape_sys_noise=q)


def update(tracker, variant, scan):
    if variant.method == "giw":
        tracker.update(scan, H.copy(), R_SENSOR.copy())
    else:
        tracker.update(scan, meas_noise_cov=R_SENSOR.copy())


def posterior_extent(tracker, variant, order):
    if variant.method == "giw":
        return giw_extent_moments(
            tracker.get_point_estimate_extent(), tracker.extent_dof
        )
    if variant.method == "rbpf":
        sample = tracker.pre_resample
        if sample is None:
            sample = (
                tracker.weights,
                tracker.rotations,
                tracker.axis,
                tracker.axis_covariances,
            )
        weights, rotations, axes, covariances = sample
        m, c = component_extent_moments(rotations, axes, covariances)
        return mixture_moments(weights, m, c)
    return gaussian_extent_moments(
        tracker.orientation, tracker.semi_axes, tracker.shape_covariance, order
    )


def evaluate(tracker, variant, x, e, order, gap):
    xhat = np.asarray(tracker.kinematic_state)
    ehat = sym(np.asarray(tracker.get_point_estimate_extent()))
    if not np.isfinite(xhat).all():
        raise ValueError("nonfinite kinematic estimate")
    metrics = point_metrics(xhat, ehat, x, e, gap)
    P = np.asarray(tracker.covariance)
    nk, sk = normalized_nees(x - xhat, P)
    np_, sp = normalized_nees(x[:3] - xhat[:3], P[:3, :3])
    kc, knll = gaussian_diagnostics(x - xhat, P, nk)
    # Native point estimates are scored above. Moment-based shape accuracy,
    # calibration, trace and log score below refer to the SAME posterior mean.
    ne, se, tr, mp, moment_error = np.nan, "moment_failed", np.nan, np.nan, ""
    mg, mg2, mgs, ma, ec, enll, qo, qc = [np.nan] * 8
    try:
        if variant.method in ("ekf-star", "qkf"):
            m, C, qo, qc, converged = checked_gaussian_extent_moments(
                tracker.orientation, tracker.semi_axes, tracker.shape_covariance, order
            )
        else:
            m, C = posterior_extent(tracker, variant, order)
            converged = True
        if not converged:
            se = "quadrature_not_converged"
            moment_error = f"whitened GH change {qc:g} at order {qo}"
        else:
            mean_metrics = point_metrics(xhat, unsvec(m), x, e, gap)
            mg, mg2, mgs, ma = [
                mean_metrics[k]
                for k in ("gwd", "gwd2", "shape_gwd", "sorted_axis_rmse")
            ]
            mp = mean_metrics["relative_extent_error"]
            if C is None:
                se = "infinite_iw_variance"
            else:
                ne, se = normalized_nees(svec(e) - m, C)
                tr = float(np.trace(C))
                ec, enll = gaussian_diagnostics(svec(e) - m, C, ne)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        moment_error = str(exc)
    ess, ess_pre, unique_rotations = np.nan, np.nan, np.nan
    if variant.method == "rbpf":
        ess = float(tracker.effective_sample_size)
        sample = tracker.pre_resample
        ess_pre = ess if sample is None else float(1.0 / (sample[0] @ sample[0]))
        unique_rotations = len(np.unique(tracker.rotations.reshape(-1, 9), axis=0))
    metrics.update(
        nees_kin=nk,
        nees_pos=np_,
        nees_extent=ne,
        nees_factorized_proxy=(nk + ne) / 2.0,
        nees_kin_status=sk,
        nees_pos_status=sp,
        nees_extent_status=se,
        moment_error=moment_error,
        kin_cov_trace=float(np.trace(P)),
        extent_cov_trace=tr,
        kin_gaussian_coverage95=kc,
        kin_gaussian_nll=knll,
        extent_gaussian_coverage95=ec,
        extent_gaussian_nll=enll,
        posterior_mean_gwd=mg,
        posterior_mean_gwd2=mg2,
        posterior_mean_shape_gwd=mgs,
        posterior_mean_sorted_axis_rmse=ma,
        posterior_mean_relative_extent_error=mp,
        gh_used_order=qo,
        gh_whitened_change=qc,
        ess=ess,
        ess_pre_resample=ess_pre,
        rbpf_unique_retained_rotations=unique_rotations,
    )
    return metrics


METRICS = (
    "gwd",
    "gwd2",
    "shape_gwd",
    "center_error",
    "velocity_error",
    "relative_extent_error",
    "sorted_axis_rmse",
    "isolated_axis_angle_deg",
    "identifiable_true_axes",
    "scored_axes",
    "nees_kin",
    "nees_pos",
    "nees_extent",
    "nees_factorized_proxy",
    "kin_cov_trace",
    "extent_cov_trace",
    "posterior_mean_relative_extent_error",
    "posterior_mean_gwd",
    "posterior_mean_gwd2",
    "posterior_mean_shape_gwd",
    "posterior_mean_sorted_axis_rmse",
    "kin_gaussian_coverage95",
    "extent_gaussian_coverage95",
    "kin_gaussian_nll",
    "extent_gaussian_nll",
    "gh_used_order",
    "gh_whitened_change",
    "ess",
    "ess_pre_resample",
    "rbpf_unique_retained_rotations",
    "predict_ms",
    "update_ms",
    "total_ms",
)
STATUS_KEYS = (
    "nees_kin_status",
    "nees_pos_status",
    "nees_extent_status",
    "moment_error",
)
ROW_KEYS = (
    (
        "scenario",
        "trial",
        "step",
        "variant",
        "method",
        "measurement_sha256",
        "status",
        "error",
    )
    + METRICS
    + STATUS_KEYS
)


def run_trial(classes, scenario_name, trial, trial_index, variant, args):
    """Return every expected row, including explicit failed/missing scans."""
    tracker = None
    error = ""
    for step, (x, e, z, W) in enumerate(
        zip(trial.states, trial.extents, trial.scans, trial.known_world_turns), 1
    ):
        row = dict(
            scenario=scenario_name,
            trial=trial_index,
            step=step,
            variant=variant.name,
            method=variant.method,
            measurement_sha256=trial.fingerprint,
            status="ok",
            error="",
        )
        if error:
            row.update(status="not_run_after_failure", error=error)
        else:
            try:
                if tracker is None:
                    tracker = make_tracker(
                        classes,
                        variant,
                        SCENARIOS[scenario_name],
                        trial,
                        args.particles,
                        args.gh_order,
                    )
                scan = z.copy()  # filter can never mutate the common scan
                t0 = time.perf_counter_ns()
                predict(tracker, variant, W)
                t1 = time.perf_counter_ns()
                update(tracker, variant, scan)
                t2 = time.perf_counter_ns()
                row.update(
                    evaluate(tracker, variant, x, e, args.gh_order, args.eigengap)
                )
                row.update(
                    predict_ms=(t1 - t0) * 1e-6,
                    update_ms=(t2 - t1) * 1e-6,
                    total_ms=(t2 - t0) * 1e-6,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                row.update(status="failed", error=error)
                print(
                    f"{scenario_name}/{trial_index}/{variant.name}/step {step}: {error}",
                    file=sys.stderr,
                )
                if args.fail_fast:
                    raise
        yield row


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_values(rows, metric):
    return np.array([r.get(metric, np.nan) for r in rows], dtype=float)


def bootstrap_mean(values, rng, n_boot=2000):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return np.nan, np.nan
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def summarize(rows, variants, args):
    """Complete-run, trajectory-cluster summaries; no pooling as independent scans."""
    summary, paired, per_step, status_counts = [], [], [], []
    index = {}
    for r in rows:
        index.setdefault((r["scenario"], r["variant"], r["trial"]), []).append(r)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0xB007]))
    cached = {}
    for sc in args.scenarios:
        for variant in variants:
            name = variant.name
            trial_rows = [index[(sc, name, t)] for t in range(args.runs)]
            for k in (
                "status",
                "nees_kin_status",
                "nees_pos_status",
                "nees_extent_status",
            ):
                counts = {}
                for rr in trial_rows:
                    for r in rr:
                        val = r.get(k, "not_available")
                        counts[val] = counts.get(val, 0) + 1
                status_counts.extend(
                    dict(scenario=sc, variant=name, field=k, value=v, count=n)
                    for v, n in sorted(counts.items())
                )
            for metric in METRICS:
                vals = {}
                n_available_scans = 0
                for t, rr in enumerate(trial_rows):
                    # Reject incomplete runs for each metric to prevent survivorship
                    # within trajectories. Angle/ESS are conditional diagnostics.
                    arr = finite_values(rr[args.burn_in :], metric)
                    valid = np.isfinite(arr)
                    n_available_scans += int(valid.sum())
                    if any(r["status"] != "ok" for r in rr):
                        continue
                    if valid.all() or (
                        metric
                        in (
                            "isolated_axis_angle_deg",
                            "ess",
                            "ess_pre_resample",
                            "rbpf_unique_retained_rotations",
                            "gh_used_order",
                            "gh_whitened_change",
                        )
                        and valid.any()
                    ):
                        vals[t] = float(arr[valid].mean())
                cached[(sc, name, metric)] = vals
                v = np.array(list(vals.values()))
                lo, hi = bootstrap_mean(v, rng, args.bootstrap)
                summary.append(
                    dict(
                        scenario=sc,
                        variant=name,
                        metric=metric,
                        mean=v.mean() if len(v) else np.nan,
                        ci95_lo=lo,
                        ci95_hi=hi,
                        median=np.median(v) if len(v) else np.nan,
                        n_complete=len(v),
                        n_expected=args.runs,
                        n_finite_scans=n_available_scans,
                        n_expected_scans=args.runs * (args.steps - args.burn_in),
                    )
                )
            for step in range(args.steps):
                for metric, dim in (
                    ("nees_kin", 6),
                    ("nees_pos", 3),
                    ("nees_extent", 6),
                ):
                    a = finite_values([rr[step] for rr in trial_rows], metric)
                    v = a[np.isfinite(a)]
                    lo, hi = bootstrap_mean(v, rng, args.bootstrap)
                    # Exact chi-square interval is only a Gaussian-reference band,
                    # never a formal test for the non-Gaussian extent posterior.
                    df = dim * len(v)
                    ref = chi2.ppf([0.025, 0.975], df) / df if df else [np.nan, np.nan]
                    per_step.append(
                        dict(
                            scenario=sc,
                            variant=name,
                            step=step + 1,
                            metric=metric,
                            mean=v.mean() if len(v) else np.nan,
                            n_valid=len(v),
                            n_expected=args.runs,
                            bootstrap_lo=lo,
                            bootstrap_hi=hi,
                            gaussian_reference_lo=ref[0],
                            gaussian_reference_hi=ref[1],
                        )
                    )
        # All pairwise differences on the intersection of valid trial IDs.
        for a, b in itertools.combinations(variants, 2):
            for metric in (
                "gwd",
                "posterior_mean_gwd",
                "posterior_mean_gwd2",
                "relative_extent_error",
                "sorted_axis_rmse",
                "nees_kin",
                "nees_extent",
                "extent_cov_trace",
                "kin_gaussian_coverage95",
                "extent_gaussian_coverage95",
                "extent_gaussian_nll",
                "update_ms",
            ):
                av, bv = cached[(sc, a.name, metric)], cached[(sc, b.name, metric)]
                common = sorted(av.keys() & bv.keys())
                d = np.array([av[t] - bv[t] for t in common])
                lo, hi = bootstrap_mean(d, rng, args.bootstrap)
                paired.append(
                    dict(
                        scenario=sc,
                        a=a.name,
                        b=b.name,
                        metric=metric,
                        mean_a_minus_b=d.mean() if len(d) else np.nan,
                        ci95_lo=lo,
                        ci95_hi=hi,
                        n_pairs=len(d),
                        n_expected=args.runs,
                    )
                )
    return summary, paired, per_step, status_counts


def variants_from_args(args):
    if args.variant:
        variants = []
        for specification in args.variant:
            fields = specification.split(":")
            try:
                if len(fields) == 2 and fields[0] == "giw":
                    v = float(fields[1])
                    if not np.isfinite(v) or v <= 4:
                        raise ValueError
                    variants.append(Variant("giw", giw_dof=v))
                elif len(fields) == 3 and fields[0] in METHODS[:-1]:
                    a, r = map(float, fields[1:])
                    if not np.isfinite([a, r]).all() or min(a, r) < 0:
                        raise ValueError
                    variants.append(Variant(fields[0], a, r))
                else:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(
                    f"invalid --variant: {specification}; use METHOD:AXIS_STD:ROT_STD or giw:DOF"
                ) from exc
        return variants
    return [
        Variant(method, a, r)
        for method in args.methods
        if method != "giw"
        for a, r in itertools.product(args.axis_std, args.rot_std)
    ] + [Variant("giw", giw_dof=v) for v in args.giw_dof if "giw" in args.methods]


def provenance():
    import pyrecest

    root = Path(pyrecest.__file__).resolve().parent

    def git(*args):
        p = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True
        )
        return p.stdout.strip() if p.returncode == 0 else None

    return dict(
        expected_source_sha=SOURCE_SHA,
        observed_git_sha=git("rev-parse", "HEAD"),
        git_status=git("status", "--porcelain", "--untracked-files=no"),
        package_path=str(root),
        pyrecest_version=importlib.metadata.version("pyrecest"),
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        processor=platform.processor(),
        threads={
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
            )
        },
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--measurements", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--source", choices=("uniform", "gaussian"), default="uniform")
    p.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=DEFAULT_SCENARIOS
    )
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument(
        "--variant",
        action="append",
        help="Explicit locked variant; METHOD:AXIS_STD:ROT_STD or giw:DOF. Overrides method/grid flags; repeat to compare different configurations.",
    )
    p.add_argument("--axis-std", nargs="+", type=float, default=[np.sqrt(1e-7)])
    p.add_argument("--rot-std", nargs="+", type=float, default=[0.001])
    p.add_argument("--giw-dof", nargs="+", type=float, default=[100.0])
    p.add_argument("--particles", type=int, default=100)
    p.add_argument("--gh-order", type=int, default=9)
    p.add_argument("--eigengap", type=float, default=0.05)
    p.add_argument("--burn-in", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-pinned", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    a = p.parse_args(argv)
    if (
        min(a.runs, a.steps, a.measurements, a.particles, a.bootstrap) < 1
        or a.seed < 0
        or not 0 <= a.burn_in < a.steps
    ):
        p.error("invalid run size, seed or burn-in")
    if a.gh_order < 3 or not 0 < a.eigengap < 1:
        p.error("GH order must be >=3 and eigengap in (0,1)")
    if any(not np.isfinite(v) or v < 0 for v in a.axis_std + a.rot_std) or any(
        not np.isfinite(v) or v <= 4 for v in a.giw_dof
    ):
        p.error(
            "shape standard deviations must be finite/nonnegative; GIW transition dof >4"
        )
    for values in (a.scenarios, a.methods, a.axis_std, a.rot_std, a.giw_dof):
        if len(set(values)) != len(values):
            p.error("duplicate scenario/method/tuning value")
    try:
        variants = variants_from_args(a)
    except ValueError as exc:
        p.error(str(exc))
    if len({v.name for v in variants}) != len(variants):
        p.error("tuning values collide after name formatting")
    return a


def main(argv=None):
    args = parse_args(argv)
    classes = load_trackers()
    meta = provenance()
    pinned = meta["observed_git_sha"] == SOURCE_SHA and meta["git_status"] == ""
    if not pinned:
        message = "Source not verified as clean pinned checkout: " + str(
            meta["observed_git_sha"]
        )
        if args.require_pinned:
            raise RuntimeError(message)
        print("WARNING:", message, file=sys.stderr)
    variants = variants_from_args(args)
    # Refuse to overwrite any existing result directory.
    args.out.mkdir(parents=True, exist_ok=False)
    meta.update(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        variants=[vars(v) | {"name": v.name} for v in variants],
        scenario_definitions={k: vars(SCENARIOS[k]) for k in args.scenarios},
        truth_rot_std=TRUTH_ROT_STD,
        truth_axis_std=TRUTH_AXIS_STD,
        dt=DT,
        source_spread_factor=0.2,
        sensor_cov=R_SENSOR.tolist(),
        kinematic_Q=QKIN.tolist(),
        rbpf_extent_reporting="weighted_posterior_before_systematic_resampling",
        rbpf_native_point_reporting="unchanged_retained_state",
        run_status="running",
    )
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    rows = []
    # Deterministic independent ordering avoids always timing one method first.
    ordering = np.random.default_rng(np.random.SeedSequence([args.seed, 0x0D3]))
    try:
        with (args.out / "scans.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ROW_KEYS)
            writer.writeheader()
            for sc in args.scenarios:
                for t in range(args.runs):
                    trial = simulate(
                        sc, args.seed, t, args.steps, args.measurements, args.source
                    )
                    for i in ordering.permutation(len(variants)):
                        result = list(
                            run_trial(classes, sc, trial, t, variants[i], args)
                        )
                        writer.writerows(result)
                        f.flush()
                        rows.extend(result)
                    print(f"{sc}: trial {t+1}/{args.runs}", flush=True)
        for filename, result in zip(
            (
                "summary.csv",
                "paired_differences.csv",
                "anees_by_step.csv",
                "status_counts.csv",
            ),
            summarize(rows, variants, args),
        ):
            write_csv(args.out / filename, result)
        meta["n_failed_rows"] = sum(r["status"] != "ok" for r in rows)
        meta["n_invalid_nees"] = {
            k: sum(r["status"] == "ok" and r.get(k + "_status") != "ok" for r in rows)
            for k in ("nees_kin", "nees_pos", "nees_extent")
        }
        if meta["n_failed_rows"]:
            meta["run_status"] = "completed_with_failures"
        elif any(meta["n_invalid_nees"].values()):
            meta["run_status"] = "completed_with_invalid_diagnostics"
        else:
            meta["run_status"] = "completed"
        meta["n_rows"] = len(rows)
    except BaseException:
        meta["run_status"] = "aborted"
        meta["error"] = traceback.format_exc()
        raise
    finally:
        (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return 0 if meta["run_status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
