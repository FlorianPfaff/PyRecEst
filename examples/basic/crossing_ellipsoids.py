"""Replay two rotating ellipsoids observed as separate, unlabeled point clouds.

All tracker and association combinations see the same simulated detections.
The tracker inputs contain no source labels or ground-truth rotations.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pyrecest.backend import get_backend_name
from pyrecest.filters import MEMEKFStar3DTracker, MEMQKF3DTracker, MEMRBPF3DTracker
from pyrecest.utils.metrics import extent_wasserstein_distance
from pyrecest.utils.point_set_registration import solve_gated_assignment

PRESETS = ("crossing", "clean", "similar", "noisy", "overpass")
TRACKERS = {
    "qkf": MEMQKF3DTracker,
    "ekf": MEMEKFStar3DTracker,
    "rbpf": MEMRBPF3DTracker,
}
_METHODS = ("centroid", "shape")
_POINTS = 28
_STEP = np.eye(6)
_STEP[:3, 3:] = np.eye(3)
_MOTION_NOISE = np.diag([0.006] * 3 + [0.002] * 3)
_SHAPE_NOISE = np.diag([0.002] * 3 + [0.001] * 3)
_UPPER = np.triu_indices(3)


def _truth(step, preset):
    """Return centers and transforms mapping the unit ball to each object."""
    t = step - 15
    centers = np.array([[0.63, 0.21, 0.09], [-0.63, 0.21, -0.09]]) * t
    if preset == "overpass":
        # Preserve the apparent crossing in plan view, separated vertically.
        centers[:, 2] = [1.5, -1.5]
    first = Rotation.from_euler(
        "xyz", [0.22, -0.40 + 0.012 * t, 0.39 + 0.026 * t]
    ).as_matrix() * [1.65, 0.66, 0.43]
    second = Rotation.from_euler(
        "xyz", [-0.35, 0.65 + 0.021 * t, -0.86 - 0.023 * t]
    ).as_matrix() * [1.42, 0.79, 0.51]
    return [(centers[0], first), (centers[1], first if preset == "similar" else second)]


def _observe(rng, center, transform, noise):
    """Sample a solid ellipsoid uniformly. Unit ball covariance is I/5."""
    points = rng.normal(size=(_POINTS, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points *= np.cbrt(rng.random((_POINTS, 1)))
    return center + points @ transform.T + rng.normal(0, noise, points.shape)


def _scan(rng, truth, step, preset, noise):
    clouds = [_observe(rng, center, transform, noise) for center, transform in truth]
    sources = [0, 1]
    if step in (7, 14, 23):
        # Draw even in the controls so the target samples stay paired.
        center = rng.uniform(-0.55, 0.55, 3)
        clouds.append(rng.normal(center, 0.18, (_POINTS, 3)))
        sources.append(None)
    order = rng.permutation(len(clouds))
    if preset in ("clean", "overpass"):
        order = [i for i in order if sources[i] is not None]
    elif step == 14:
        order = [i for i in order if sources[i] != 0]
    return [clouds[i] for i in order], [sources[i] for i in order]


def _initialize(cloud, noise_cov, model, seed, track):
    """Infer a right-handed principal frame and semi-axes from the first cloud."""
    values, basis = np.linalg.eigh(np.cov(cloud.T) - noise_cov)
    orientation = basis[:, ::-1].copy()
    if np.linalg.det(orientation) < 0:
        orientation[:, -1] *= -1
    # Floor poorly resolved semi-axes at 0.32 m after subtracting sensor noise.
    axes = np.sqrt(np.maximum(5 * values[::-1], 0.32**2))
    options = {}
    if model == "rbpf":
        # Independent streams per track, paired across association rules.
        options = {"n_particles": 128, "rng": np.random.SeedSequence([seed, track + 1])}
    return TRACKERS[model](
        kinematic_state=np.r_[cloud.mean(axis=0), np.zeros(3)],
        covariance=np.diag([0.05] * 3 + [0.6] * 3),
        orientation=orientation,
        semi_axes=axes,
        shape_covariance=np.diag([0.04] * 3 + [0.06] * 3),
        minimum_axis_length=0.1,
        **options,
    )


def _associate(trackers, clouds, noise_cov, use_shape):
    """One-to-one matching of predicted tracks to unlabeled clouds."""
    costs = np.empty((len(trackers), len(clouds)))
    for i, tracker in enumerate(trackers):
        center_cov = tracker.covariance[:3, :3] + 0.22**2 * np.eye(3)
        if use_shape:
            predicted = tracker.extent / 5 + noise_cov
        for j, cloud in enumerate(clouds):
            delta = cloud.mean(axis=0) - tracker.kinematic_state[:3]
            costs[i, j] = delta @ np.linalg.solve(center_cov, delta)
            if use_shape:
                # Gaussian covariance deviance for the centered 3-D cloud.
                ratio = np.linalg.solve(predicted, np.cov(cloud.T))
                costs[i, j] += (len(cloud) - 1) * (
                    np.trace(ratio) - np.linalg.slogdet(ratio)[1] - 3
                )
    indices = solve_gated_assignment(costs, max_cost=36.0)
    return [None if index < 0 else int(index) for index in indices]


def _pack(center, extent):
    """Store xyz followed by the six upper-triangular entries of the extent."""
    return np.round(np.r_[center, extent[_UPPER]], 5).tolist()


def _extent(ellipsoid):
    xx, xy, xz, yy, yz, zz = ellipsoid[3:]
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _follow(trackers, clouds, noise_cov, model, method, seed):
    if not trackers:
        # Assign persistent identities by starting position in world coordinates.
        assignments = sorted(range(2), key=lambda j: clouds[j][:, 0].mean())
        trackers.extend(
            _initialize(clouds[index], noise_cov, model, seed, i)
            for i, index in enumerate(assignments)
        )
    else:
        for tracker in trackers:
            tracker.predict_linear(
                _STEP, sys_noise=_MOTION_NOISE, shape_sys_noise=_SHAPE_NOISE
            )
        assignments = _associate(trackers, clouds, noise_cov, method == "shape")
        for tracker, index in zip(trackers, assignments, strict=True):
            if index is not None:
                tracker.update(clouds[index].T, meas_noise_cov=noise_cov)
    estimates = [_pack(t.kinematic_state[:3], t.extent) for t in trackers]
    return {"tracks": estimates, "assignments": assignments}


def _metrics(frames, model, method):
    errors = []
    shape_errors = []
    wrong = clutter = misses = 0
    for frame in frames:
        result = frame[model][method]
        for i, index in enumerate(result["assignments"]):
            estimate = result["tracks"][i]
            truth = frame["truth"][i]
            delta = np.subtract(estimate[:3], truth[:3])
            errors.append(delta @ delta)
            shape_errors.append(
                extent_wasserstein_distance(
                    _extent(estimate),
                    _extent(truth),
                )
            )
            if index is None:
                misses += 1
            elif frame["sources"][index] is None:
                clutter += 1
            elif frame["sources"][index] != i:
                wrong += 1
    return {
        "rmse": round(float(np.sqrt(np.mean(errors))), 4),
        "shape_error": round(float(np.mean(shape_errors)), 4),
        "wrong": wrong,
        "clutter": clutter,
        "misses": misses,
    }


def simulate(preset="crossing", seed=42):
    """Compute six independent tracking histories for one shared set of scans."""
    if get_backend_name() != "numpy":
        raise RuntimeError("This example requires PYRECEST_BACKEND=numpy.")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose one of {PRESETS}.")
    rng = np.random.default_rng(seed)
    noise = 0.28 if preset == "noisy" else 0.08
    noise_cov = np.eye(3) * noise**2
    trackers = {(model, method): [] for model in TRACKERS for method in _METHODS}
    frames = []
    for step in range(31):
        truth = _truth(step, preset)
        clouds, sources = _scan(rng, truth, step, preset, noise)
        frame = {
            "step": step,
            "truth": [_pack(center, a @ a.T) for center, a in truth],
            "clouds": [cloud.round(4).tolist() for cloud in clouds],
            "sources": sources,
        }
        for model in TRACKERS:
            frame[model] = {
                method: _follow(
                    trackers[model, method], clouds, noise_cov, model, method, seed
                )
                for method in _METHODS
            }
        frames.append(frame)
    return {
        "preset": preset,
        "seed": seed,
        "frames": frames,
        "metrics": {
            model: {method: _metrics(frames, model, method) for method in _METHODS}
            for model in TRACKERS
        },
    }


def render_html(seed=42):
    """Render the same standalone replay for local use and the documentation."""
    data = {name: simulate(name, seed) for name in PRESETS}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("__ELLIPSOID_DATA__", payload.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for all scenes"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("ellipsoids.html"), help="Standalone replay"
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output.resolve() == Path(__file__).with_suffix(".html").resolve():
        parser.error("Choose an output path different from the HTML template")
    args.output.write_text(render_html(args.seed), encoding="utf-8")
    print(f"Open {args.output.resolve().as_uri()} in a browser.")


if __name__ == "__main__":
    main()
