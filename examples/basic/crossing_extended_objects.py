"""Two rotating extended objects observed as unlabeled, pre-segmented clouds.

Both methods use the same observations and two independent MEM-QKF trackers.
Only association differs. Truth labels are kept for display and scoring.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pyrecest.backend import get_backend_name
from pyrecest.filters import MEMQKFTracker
from pyrecest.utils.point_set_registration import solve_gated_assignment

PRESETS = ("crossing", "clean", "similar", "noisy")
_METHODS = ("centroid", "shape")
_STEP = np.eye(4)
_STEP[:2, 2:] = np.eye(2)


def _truth(step, preset):
    t = step - 15
    first = [0.27 + 0.025 * t, 1.55, 0.48]
    second = first if preset == "similar" else [-1.05 - 0.03 * t, 1.22, 0.66]
    return np.array([[0.6 * t, 0.21 * t, *first], [-0.6 * t, 0.21 * t, *second]])


def _observe(rng, ellipse, noise):
    """Sample the interior uniformly, matching the MEM multiplicative variance 1/4."""
    x, y, angle, a, b = ellipse
    theta = rng.uniform(0, 2 * np.pi, 16)
    disk = np.column_stack((np.cos(theta), np.sin(theta)))
    disk *= np.sqrt(rng.random((len(theta), 1)))
    c, s = np.cos(angle), np.sin(angle)
    points = (disk * [a, b]) @ np.array([[c, s], [-s, c]])
    return points + [x, y] + rng.normal(0, noise, points.shape)


def _scan(rng, truth, step, preset, noise):
    clouds = [_observe(rng, ellipse, noise) for ellipse in truth]
    sources = [0, 1]
    if step in (7, 14, 23):
        # Draw even in the clean control to preserve the same target returns.
        center = rng.uniform(-0.7, 0.7, 2)
        clouds.append(rng.normal(center, 0.18, (16, 2)))
        sources.append(None)
    order = rng.permutation(len(clouds))
    if preset == "clean":
        order = [i for i in order if sources[i] is not None]
    elif step == 14:
        # The left-starting object goes undetected just before crossing.
        order = [i for i in order if sources[i] != 0]
    return [clouds[i] for i in order], [sources[i] for i in order]


def _initialize(cloud, noise_cov):
    """Estimate the initial ellipse from the first observed cloud, at rest."""
    variances, basis = np.linalg.eigh(np.cov(cloud.T) - noise_cov)
    angle = np.arctan2(basis[1, 1], basis[0, 1])
    axes = 2 * np.sqrt(np.maximum(variances[::-1], 0.04))
    return MEMQKFTracker(
        kinematic_state=np.r_[cloud.mean(axis=0), 0.0, 0.0],
        covariance=np.diag([0.05, 0.05, 0.6, 0.6]),
        shape_state=np.r_[angle, axes],
        shape_covariance=np.diag([0.08, 0.12, 0.12]),
        default_meas_noise_cov=noise_cov,
        update_mode="batch",
    )


def _associate(trackers, clouds, noise_cov, use_shape):
    """Gated, one-to-one assignment with no access to object identities."""
    costs = np.empty((len(trackers), len(clouds)))
    for i, tracker in enumerate(trackers):
        # Use the same nominal centroid noise for both methods. Position
        # uncertainty widens the gate while velocity is being learned.
        center_cov = tracker.covariance[:2, :2] + 0.25**2 * np.eye(2)
        if use_shape:
            predicted = 0.25 * tracker.extent + noise_cov
        for j, cloud in enumerate(clouds):
            delta = cloud.mean(axis=0) - tracker.kinematic_state[:2]
            costs[i, j] = delta @ np.linalg.solve(center_cov, delta)
            if use_shape:
                # Gaussian covariance deviance for the centered cloud. This
                # compares both size and orientation, invariant to axis flips.
                ratio = np.linalg.solve(predicted, np.cov(cloud.T))
                costs[i, j] += (len(cloud) - 1) * (
                    np.trace(ratio) - np.linalg.slogdet(ratio)[1] - 2
                )
    indices = solve_gated_assignment(costs, max_cost=25.0)
    return [None if index < 0 else int(index) for index in indices]


def _follow(trackers, clouds, noise_cov, method):
    if not trackers:
        # Fixed track identities: A starts on the left and B on the right.
        assignments = sorted(range(2), key=lambda j: clouds[j][:, 0].mean())
        trackers.extend(_initialize(clouds[j], noise_cov) for j in assignments)
    else:
        for tracker in trackers:
            tracker.predict_linear(
                _STEP,
                sys_noise=np.diag([0.006, 0.006, 0.002, 0.002]),
                shape_sys_noise=np.diag([0.002, 0.001, 0.001]),
            )
        assignments = _associate(trackers, clouds, noise_cov, method == "shape")
        for tracker, index in zip(trackers, assignments):
            if index is not None:
                tracker.update(clouds[index].T)
    estimates = [
        np.r_[tracker.kinematic_state[:2], tracker.shape_state] for tracker in trackers
    ]
    return {"tracks": np.round(estimates, 4).tolist(), "assignments": assignments}


def _metrics(frames, method):
    errors = []
    wrong = clutter = misses = 0
    for frame in frames:
        for i, index in enumerate(frame[method]["assignments"]):
            center = np.array(frame[method]["tracks"][i][:2])
            delta = center - frame["truth"][i][:2]
            errors.append(delta @ delta)
            if index is None:
                misses += 1
            elif frame["sources"][index] is None:
                clutter += 1
            elif frame["sources"][index] != i:
                wrong += 1
    return {
        "rmse": round(float(np.sqrt(np.mean(errors))), 4),
        "wrong": wrong,
        "clutter": clutter,
        "misses": misses,
    }


def simulate(preset="crossing", seed=42):
    """Return a JSON-ready replay. Ellipses are [x, y, angle in radians, a, b]."""
    if get_backend_name() != "numpy":
        raise RuntimeError("This example requires PYRECEST_BACKEND=numpy.")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose one of {PRESETS}.")
    rng = np.random.default_rng(seed)
    noise = 0.28 if preset == "noisy" else 0.08
    noise_cov = np.eye(2) * noise**2
    trackers = {method: [] for method in _METHODS}
    frames = []
    for step in range(31):
        truth = _truth(step, preset)
        clouds, sources = _scan(rng, truth, step, preset, noise)
        frame = {
            "step": step,
            "truth": truth.round(4).tolist(),
            "clouds": [cloud.round(4).tolist() for cloud in clouds],
            "sources": sources,
        }
        for method in _METHODS:
            frame[method] = _follow(trackers[method], clouds, noise_cov, method)
        frames.append(frame)
    return {
        "preset": preset,
        "seed": seed,
        "frames": frames,
        "metrics": {method: _metrics(frames, method) for method in _METHODS},
    }


def render_html(seed=42):
    """Render the same standalone replay for local use and the documentation."""
    data = {name: simulate(name, seed) for name in PRESETS}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("__CROSSING_DATA__", payload.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for all scenes"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("crossing.html"), help="Standalone replay"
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
