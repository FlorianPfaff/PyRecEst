"""Regression tests for the 3D ellipsoid crossing replay."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrecest.backend import get_backend_name
from pyrecest.utils.metrics import extent_wasserstein_distance

pytestmark = pytest.mark.skipif(
    get_backend_name() != "numpy", reason="NumPy-only spatial trackers"
)
EXAMPLE = Path(__file__).resolve().parents[2] / "examples/basic/crossing_ellipsoids.py"
TRACKERS = ("qkf", "ekf", "rbpf")


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(EXAMPLE))


@pytest.fixture(scope="module")
def crossing(example):
    return example["simulate"]()


def _unpack(ellipsoids):
    """Reconstruct the symmetric extent from the six stored upper entries."""
    data = np.asarray(ellipsoids)
    assert data.shape == (31, 2, 9)
    extent = data[..., [[3, 4, 5], [4, 6, 7], [5, 7, 8]]]
    assert np.all(np.linalg.eigvalsh(extent) > 0)
    return data[..., :3], extent


def test_seed_reproduces_observations_and_particle_tracks(example, crossing):
    saved = json.loads(json.dumps(crossing, allow_nan=False))
    assert saved == example["simulate"](seed=42)
    initial = saved["frames"][0]["rbpf"]
    assert initial["centroid"] == initial["shape"]


def test_crossing_in_three_dimensions(crossing):
    frames = crossing["frames"]
    centers, extents = _unpack([frame["truth"] for frame in frames])
    assert np.all(np.ptp(centers[:, :, 2], axis=0) > 0)
    np.testing.assert_allclose(centers[15, 0], centers[15, 1])
    assert not np.allclose(extents[15, 0], extents[15, 1])
    assert 0 not in frames[14]["sources"]
    assert None in frames[14]["sources"]
    for frame in frames:
        assert len(frame["sources"]) == len(frame["clouds"])
        for cloud in frame["clouds"]:
            assert np.asarray(cloud).shape[1] == 3


def test_overpass_separates_objects_only_in_depth_at_crossing(example):
    (first, _), (second, _) = example["_truth"](15, "overpass")
    np.testing.assert_allclose(first[:2], second[:2])
    assert abs(first[2] - second[2]) == pytest.approx(3.0)


@pytest.mark.parametrize("method", ["centroid", "shape"])
def test_trackers_share_observations_and_score_their_own_estimates(crossing, method):
    frames = crossing["frames"]
    truth, reference = _unpack([f["truth"] for f in frames])
    initial = np.mean(frames[0]["clouds"], axis=1)
    histories = []
    for model in TRACKERS:
        results = [f[model][method] for f in frames]
        centers, extents = _unpack([r["tracks"] for r in results])
        np.testing.assert_allclose(
            centers[0], initial[initial[:, 0].argsort()], atol=1e-4
        )
        assert all(not np.allclose(extents, other) for other in histories)
        histories.append(extents)

        scores = crossing["metrics"][model][method]
        rmse = np.sqrt(np.mean(np.sum((centers - truth) ** 2, axis=-1)))
        errors = [
            extent_wasserstein_distance(estimate, target)
            for estimate, target in zip(
                extents.reshape(-1, 3, 3), reference.reshape(-1, 3, 3), strict=True
            )
        ]
        assert scores["rmse"] == pytest.approx(rmse, abs=5e-5)
        assert scores["shape_error"] == pytest.approx(np.mean(errors), abs=5e-5)


def test_assignments_are_one_to_one_and_counts_match_sources(crossing):
    for model in TRACKERS:
        for method in ("centroid", "shape"):
            counts = {"misses": 0, "clutter": 0, "wrong": 0}
            for frame in crossing["frames"]:
                assignments = frame[model][method]["assignments"]
                assert len(assignments) == 2
                assert assignments[0] is None or assignments[0] != assignments[1]
                for track, index in enumerate(assignments):
                    if index is None:
                        counts["misses"] += 1
                        continue
                    assert 0 <= index < len(frame["sources"])
                    source = frame["sources"][index]
                    if source is None:
                        counts["clutter"] += 1
                    elif source != track:
                        counts["wrong"] += 1
            scores = crossing["metrics"][model][method]
            assert counts == {key: scores[key] for key in counts}
