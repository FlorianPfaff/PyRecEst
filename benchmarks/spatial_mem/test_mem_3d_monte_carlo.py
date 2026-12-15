"""Numerical/statistical tests; the actual PyRecEst integration test is optional."""

import importlib.util
from types import SimpleNamespace

import mem_3d_monte_carlo as b
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import invwishart


def test_source_moments_and_radius():
    rng = np.random.default_rng(42)
    x = b.sample_unit_ball(rng, 150_000)
    assert np.max(np.linalg.norm(x, axis=0)) <= 1.0
    np.testing.assert_allclose(x.mean(axis=1), 0, atol=0.003)
    np.testing.assert_allclose(np.cov(x), np.eye(3) / 5, atol=0.003)
    np.testing.assert_allclose(np.mean(x[0] ** 4), 3 / 35, atol=0.0015)


def test_seeded_trial_and_access_boundary():
    a = b.simulate("unknown-turn", 42, 0, 10, 3)
    z = b.simulate("unknown-turn", 42, 0, 10, 3)
    assert a.fingerprint == z.fingerprint and a.particle_seed == z.particle_seed
    assert a.fingerprint != b.simulate("unknown-turn", 42, 1, 10, 3).fingerprint
    assert a.fingerprint != b.simulate("unknown-turn", 43, 0, 10, 3).fingerprint
    np.testing.assert_array_equal(a.known_world_turns, np.tile(np.eye(3), (10, 1, 1)))
    assert a.scans.shape == (10, 3, 3) and not a.scans.flags.writeable
    assert not np.array_equal(
        b.simulate("known-turn", 42, 0, 10, 3).known_world_turns, a.known_world_turns
    )
    g = b.simulate("unknown-turn", 42, 0, 10, 3, "gaussian")
    np.testing.assert_array_equal(g.states, a.states)
    np.testing.assert_array_equal(g.extents, a.extents)
    assert g.fingerprint != a.fingerprint
    with pytest.raises(ValueError):
        a.scans[0, 0, 0] = 0


@pytest.mark.parametrize("name", ["near-axisymmetric", "near-sphere", "sphere"])
def test_symmetry_scenarios(name):
    t = b.simulate(name, 42, 0, 10, 5)
    true = np.sort(np.square(b.SCENARIOS[name].axes))
    np.testing.assert_allclose(
        np.linalg.eigvalsh(t.extents), np.tile(true, (10, 1)), atol=1e-12
    )
    for x, e in zip(t.states, t.extents):
        m = b.point_metrics(x, e, x, e)
        assert m["gwd"] < 1e-6 and m["relative_extent_error"] == 0.0
        assert m["identifiable_true_axes"] == (1 if name == "near-axisymmetric" else 0)
        if name != "near-axisymmetric":
            assert np.isnan(m["isolated_axis_angle_deg"])


def test_permutation_and_rotation_invariance():
    R = Rotation.from_rotvec([0.2, 0.3, -0.4]).as_matrix()
    a = np.array([4.0, 2.0, 1.0])
    E = b.extent(R, a)
    # Proper cyclic permutation and two sign flips, paired with relabelled axes.
    Rp = R[:, [2, 0, 1]] @ np.diag([-1, -1, 1])
    np.testing.assert_allclose(E, b.extent(Rp, a[[2, 0, 1]]), atol=1e-12)
    x = np.arange(6.0)
    m = b.point_metrics(x, b.extent(Rp, a[[2, 0, 1]]), x, E)
    assert m["gwd"] < 1e-6 and m["sorted_axis_rmse"] < 1e-12
    assert m["relative_extent_error"] < 1e-12 and m["isolated_axis_angle_deg"] < 1e-5
    # Shape rotation within equal eigenvalue plane must be invisible.
    a = np.array([4.0, 2.0, 2.0])
    E = b.extent(R, a)
    np.testing.assert_allclose(
        E, b.extent(R @ Rotation.from_rotvec([1.2, 0, 0]).as_matrix(), a), atol=1e-12
    )
    # Orthogonal change of world coordinates preserves shape and center GWD.
    W = Rotation.from_rotvec([0.7, -0.1, 0.2]).as_matrix()
    E2 = np.diag([3.0, 7.0, 2.0])
    np.testing.assert_allclose(
        b.gwd_squared(W @ x[:3], W @ E @ W.T, W @ np.ones(3), W @ E2 @ W.T),
        b.gwd_squared(x[:3], E, np.ones(3), E2),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        b.gwd_squared(np.zeros(3), np.diag([4.0, 9.0, 16.0]), np.zeros(3), np.eye(3)),
        [14.0, 14.0],
    )


def test_svec_isometry_and_nees():
    rng = np.random.default_rng(123)
    A = b.sym(rng.normal(size=(3, 3)))
    np.testing.assert_allclose(np.linalg.norm(b.svec(A)), np.linalg.norm(A))
    np.testing.assert_allclose(b.unsvec(b.svec(A)), A)
    e = rng.normal(size=6)
    M = rng.normal(size=(6, 6))
    C = M @ M.T + np.eye(6)
    n, status = b.normalized_nees(e, C)
    assert status == "ok"
    np.testing.assert_allclose(n, e @ np.linalg.solve(C, e) / 6)
    np.testing.assert_allclose(b.normalized_nees(e, C * 0.5)[0], 2 * n)
    assert (
        b.normalized_nees(e, np.diag([1] * 5 + [0]))[1] == "singular_or_ill_conditioned"
    )
    assert (
        b.normalized_nees(e, np.diag([1] * 5 + [1e-15]))[1]
        == "singular_or_ill_conditioned"
    )
    assert (
        b.normalized_nees(e, np.diag([1] * 5 + [-1]))[1]
        == "singular_or_ill_conditioned"
    )


def test_gaussian_axis_moments_against_mc():
    rng = np.random.default_rng(0)
    R = Rotation.from_rotvec([0.2, 0.3, 0.1]).as_matrix()
    a = np.array([3.0, 2.0, 1.0])
    C = np.array([[0.2, 0.02, 0.03], [0.02, 0.12, -0.01], [0.03, -0.01, 0.08]])
    m, c = b.component_extent_moments(R[None], a[None], C[None])
    axes = rng.multivariate_normal(a, C, size=160_000)
    samples = b.svec(b.extent(R, axes))
    np.testing.assert_allclose(m[0], samples.mean(axis=0), atol=0.025)
    np.testing.assert_allclose(c[0], np.cov(samples, rowvar=False), atol=0.1)


def test_gaussian_shape_moments_and_normalized_nees_against_mc():
    rng = np.random.default_rng(57)
    a = np.array([4.0, 2.5, 1.4])
    R = b.R0
    L = np.diag([0.25, 0.25, 0.25, 0.4, 0.3, 0.25])
    L[3, 0] = 0.08
    L[4, 1] = -0.05
    C = L @ L.T
    m, c = b.gaussian_extent_moments(R, a, C, order=7)
    samples = rng.multivariate_normal(np.zeros(6), C, size=150_000)
    ext = b.svec(
        b.extent(
            R @ Rotation.from_rotvec(samples[:, :3]).as_matrix(), a + samples[:, 3:]
        )
    )
    np.testing.assert_allclose(m, ext.mean(axis=0), atol=0.03)
    np.testing.assert_allclose(c, np.cov(ext, rowvar=False), atol=0.14)
    white = np.linalg.solve(np.linalg.cholesky(c), (ext - m).T)
    assert abs(np.mean(np.sum(white**2, axis=0) / 6) - 1.0) < 0.02
    # This check guards the tangent mapping, not estimator calibration.
    m5, c5 = b.gaussian_extent_moments(R, a, C, order=5)
    np.testing.assert_allclose(m, m5, atol=0.001)
    np.testing.assert_allclose(c, c5, atol=0.02)


def test_giw_moments_against_scipy_inverse_wishart():
    rng = np.random.default_rng(61)
    M = np.array([[4.0, 0.5, 0.3], [0.5, 3.0, 0.4], [0.3, 0.4, 2.0]])
    v = 25.0
    nu = v - 4.0
    k = v - 8.0
    m, c = b.giw_extent_moments(M, v)
    sample = b.svec(invwishart.rvs(df=nu, scale=k * M, size=120_000, random_state=rng))
    np.testing.assert_allclose(m, sample.mean(axis=0), atol=0.014)
    np.testing.assert_allclose(c, np.cov(sample, rowvar=False), atol=0.045)
    z = np.linalg.solve(np.linalg.cholesky(c), (sample - m).T)
    assert abs(np.mean(np.sum(z * z, axis=0) / 6) - 1.0) < 0.025
    assert b.giw_extent_moments(M, 10.0)[1] is None


@pytest.mark.parametrize("name", list(b.SCENARIOS))
def test_matched_giw_prior(name):
    s = b.SCENARIOS[name]
    m, c, _, _, ok = b.checked_gaussian_extent_moments(b.R0, s.axes, s.shape_prior, 9)
    assert ok
    v, V = b.matched_giw_prior(s, 9)
    mi, ci = b.giw_extent_moments(V / (v - 8.0), v)
    np.testing.assert_allclose(mi, m, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(ci), np.trace(c), rtol=1e-12)


def test_mixture_total_covariance():
    w = np.array([0.25, 0.75])
    m = np.array([[0.0, 2.0], [4.0, 0.0]])
    C = np.stack([np.eye(2), 2 * np.eye(2)])
    mu, c = b.mixture_moments(w, m, C)
    np.testing.assert_allclose(mu, [3.0, 0.5])
    np.testing.assert_allclose(c, [[4.75, -1.5], [-1.5, 2.5]])


def test_known_world_rotation_adapter():
    W = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    R = b.R0
    a = np.array([3.0, 2.0, 1.0])

    class Local:
        orientation = R.copy()

        def predict_linear(self, *args, **kwargs):
            self.kw = kwargs

    class Particles:
        rotations = np.stack([R, R @ W])

        def predict_linear(self, *args, **kwargs):
            self.kw = kwargs

    class GIW:
        def predict(self, *args, **kwargs):
            self.kw = kwargs

    for name in ("ekf-star", "qkf"):
        t = Local()
        b.predict(t, b.Variant(name, 0.2, 0.01), W)
        np.testing.assert_allclose(b.extent(t.orientation, a), W @ b.extent(R, a) @ W.T)
        np.testing.assert_allclose(
            np.diag(t.kw["shape_sys_noise"]), [0.01**2] * 3 + [0.2**2] * 3
        )
    t = Particles()
    before = t.rotations.copy()
    b.predict(t, b.Variant("rbpf", 0.25, 0.02), W)
    np.testing.assert_allclose(t.rotations, W @ before)
    t = GIW()
    b.predict(t, b.Variant("giw", giw_dof=100.0), W)
    np.testing.assert_allclose(t.kw["extent_transition_matrix"], W)


def test_failure_accounting_and_paired_summary():
    # Mock class for the orchestration only. Not a filter result.
    class Mock:
        def __init__(
            self, kinematic_state, covariance, orientation, semi_axes, shape_covariance
        ):
            self.kinematic_state = kinematic_state
            self.covariance = covariance
            self.orientation = orientation
            self.semi_axes = semi_axes
            self.shape_covariance = shape_covariance

        def predict_linear(self, F, **kwargs):
            self.kinematic_state = F @ self.kinematic_state

        def update(self, scan, **kwargs):
            scan[:] = np.nan  # verify common trial isolated

        def get_point_estimate_extent(self):
            return b.extent(self.orientation, self.semi_axes)

    class Failing(Mock):
        def update(self, *args, **kwargs):
            raise ValueError("deliberate test failure")

    args = SimpleNamespace(
        particles=10,
        gh_order=3,
        eigengap=0.05,
        fail_fast=False,
        runs=2,
        steps=3,
        scenarios=["static"],
        seed=99,
        burn_in=0,
        bootstrap=100,
    )
    variants = [b.Variant("ekf-star", 0.1, 0.01), b.Variant("qkf", 0.1, 0.01)]
    rows = []
    for t in range(args.runs):
        trial = b.simulate("static", args.seed, t, args.steps, 4)
        orig = trial.scans.copy()
        for variant in variants:
            rows.extend(
                b.run_trial(
                    {"ekf-star": Mock, "qkf": Failing},
                    "static",
                    trial,
                    t,
                    variant,
                    args,
                )
            )
        np.testing.assert_array_equal(trial.scans, orig)
    assert len(rows) == 12
    assert sum(r["status"] == "failed" for r in rows) == 2
    assert sum(r["status"] == "not_run_after_failure" for r in rows) == 4
    summary, paired, by_step, status = b.summarize(rows, variants, args)

    def get(v):
        return next(
            r for r in summary if r["variant"] == v.name and r["metric"] == "gwd"
        )

    assert get(variants[0])["n_complete"] == 2 and get(variants[1])["n_complete"] == 0
    assert all(r["n_pairs"] == 0 for r in paired)
    assert len(by_step) == 18
    assert any(r["value"] == "failed" and r["count"] == 2 for r in status)


@pytest.mark.skipif(
    importlib.util.find_spec("pyrecest") is None,
    reason="actual PyRecEst package unavailable",
)
@pytest.mark.parametrize(
    "scenario", ["known-turn", "unknown-turn", "near-axisymmetric", "near-sphere"]
)
@pytest.mark.parametrize("count", [1, 3, 10])
@pytest.mark.parametrize("method", b.METHODS)
def test_real_four_filter_integration(scenario, count, method):
    if method == "giw" and count < 4:
        pytest.skip("Factorized GIW requires at least d+1=4 measurements per 3D scan")
    classes = b.load_trackers()
    trial = b.simulate(scenario, 123, 0, 3, count)
    args = SimpleNamespace(particles=32, gh_order=3, eigengap=0.05, fail_fast=True)
    variant = (
        b.Variant("giw", giw_dof=100.0)
        if method == "giw"
        else b.Variant(method, 0.03, 0.03)
    )
    rows = list(b.run_trial(classes, scenario, trial, 0, variant, args))
    assert len(rows) == 3 and all(r["status"] == "ok" for r in rows)
    assert all(np.isfinite(r["gwd"]) and np.isfinite(r["nees_kin"]) for r in rows)
    assert all(r["measurement_sha256"] == trial.fingerprint for r in rows)


def test_quadrature_refinement_for_broad_prior():
    s = b.SCENARIOS["unknown-initial"]
    m, c, o, d, ok = b.checked_gaussian_extent_moments(b.R0, s.axes, s.shape_prior, 5)
    assert ok and o >= 9 and d <= 0.01
    m15, c15 = b.gaussian_extent_moments(b.R0, s.axes, s.shape_prior, 15)
    assert np.linalg.norm(c - c15) / np.linalg.norm(c15) < 0.001
    np.testing.assert_allclose(m, m15, atol=0.0001)


def test_gaussian_reference_coverage_and_log_score():
    c = np.diag([2.0, 3.0, 4.0])
    e = np.array([0.1, 0.2, 0.3])
    n, _ = b.normalized_nees(e, c)
    coverage, nll = b.gaussian_diagnostics(e, c, n)
    assert coverage == 1.0
    from scipy.stats import multivariate_normal

    np.testing.assert_allclose(
        nll, -multivariate_normal.logpdf(e, mean=np.zeros(3), cov=c)
    )
    assert b.gaussian_diagnostics(e, c, 100.0)[0] == 0.0


def test_unbiased_scan_scatter_and_gaussian_closure_mismatch():
    rng = np.random.default_rng(42)
    n = 3
    h = b.sample_unit_ball(rng, 150_000 * n).T.reshape(-1, n, 3)
    h = h - h.mean(axis=1, keepdims=True)
    S = np.einsum("pni,pnj->pij", h, h) / (n - 1)
    np.testing.assert_allclose(S.mean(axis=0), np.eye(3) / 5, atol=0.002)
    # The biased denominator N would produce a 2/3 scale at N=3.
    np.testing.assert_allclose(
        (S * (n - 1) / n).mean(axis=0), np.eye(3) * 2 / 15, atol=0.002
    )


def test_haar_truth_does_not_change_filter_prior():
    s = b.SCENARIOS["blind-attitude"]
    assert s.haar_initial and s.prior_rot_std == 0.85
    a = b.simulate("blind-attitude", 7, 0, 3, 5)
    assert np.array_equal(a.known_world_turns, np.tile(np.eye(3), (3, 1, 1)))
    assert np.linalg.norm(a.extents[0] - b.extent(b.R0, s.axes)) > 1.0


def test_locked_variant_cli():
    a = b.parse_args(
        [
            "--out",
            "dummy",
            "--variant",
            "ekf-star:.2:.04",
            "--variant",
            "rbpf:.01:.06",
            "--variant",
            "giw:70",
        ]
    )
    variants = b.variants_from_args(a)
    assert (
        len(variants) == 3
        and variants[0].axis_std == 0.2
        and variants[1].rot_std == 0.06
        and variants[2].giw_dof == 70.0
    )
    with pytest.raises(SystemExit):
        b.parse_args(["--out", "dummy", "--variant", "giw:3"])
    with pytest.raises(SystemExit):
        b.parse_args(["--out", "dummy", "--variant", "qkf:-1:.1"])


@pytest.mark.skipif(
    importlib.util.find_spec("pyrecest") is None,
    reason="actual PyRecEst package unavailable",
)
def test_rbpf_extent_scored_before_resampling_without_changing_recursion():
    from pyrecest.filters import MEMRBPF3DTracker

    name = "unknown-initial"
    scenario = b.SCENARIOS[name]
    trial = b.simulate(name, 20261213, 4, 3, 30)
    variant = b.Variant("rbpf", np.sqrt(1e-7), 0.001)
    make = lambda cls: b.make_tracker({"rbpf": cls}, variant, scenario, trial, 100, 9)
    observed = make(b.observe_rbpf_resampling(MEMRBPF3DTracker))
    native, weighted = make(MEMRBPF3DTracker), make(MEMRBPF3DTracker)
    weighted.resampling_threshold = 0

    for tracker in (observed, native, weighted):
        b.predict(tracker, variant, trial.known_world_turns[0])
        b.update(tracker, variant, trial.scans[0].copy())

    for attr in (
        "rotations",
        "axis",
        "axis_covariances",
        "weights",
        "kinematic_state",
        "covariance",
    ):
        np.testing.assert_array_equal(getattr(observed, attr), getattr(native, attr))
    assert observed.rng.bit_generator.state == native.rng.bit_generator.state
    assert observed.pre_resample is not None
    assert np.unique(native.rotations.reshape(-1, 9), axis=0).shape[0] == 2

    expected = b.mixture_moments(
        weighted.weights,
        *b.component_extent_moments(
            weighted.rotations, weighted.axis, weighted.axis_covariances
        ),
    )
    actual = b.posterior_extent(observed, variant, 9)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, atol=1e-12)

    collapsed = b.mixture_moments(
        native.weights,
        *b.component_extent_moments(
            native.rotations, native.axis, native.axis_covariances
        ),
    )
    assert (
        b.normalized_nees(b.svec(trial.extents[0]) - collapsed[0], collapsed[1])[1]
        == "singular_or_ill_conditioned"
    )
    row = b.evaluate(observed, variant, trial.states[0], trial.extents[0], 9, 0.05)
    assert row["nees_extent_status"] == "ok"
    assert row["ess_pre_resample"] < 2
    assert row["ess"] == pytest.approx(100)
    assert row["rbpf_unique_retained_rotations"] == 2

    for tracker in (observed, native):
        tracker.resampling_threshold = 0
        b.predict(tracker, variant, trial.known_world_turns[1])
        b.update(tracker, variant, trial.scans[1].copy())
    assert observed.pre_resample is None
    np.testing.assert_array_equal(observed.rotations, native.rotations)
    np.testing.assert_array_equal(observed.weights, native.weights)
    assert observed.rng.bit_generator.state == native.rng.bit_generator.state
