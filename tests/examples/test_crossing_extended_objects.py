"""Regression tests for the two-object association example."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrecest.backend import get_backend_name
from pyrecest.tracking.ellipse_geometry import extent_matrix_from_shape
from pyrecest.utils.metrics import extent_wasserstein_distance

pytestmark = pytest.mark.skipif(
    get_backend_name() != "numpy", reason="NumPy-only crossing example"
)
TRACKERS = ("qkf", "ekf", "giw")
EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/basic/crossing_extended_objects.py"
)


@pytest.fixture(scope="module")
def simulate():
    return runpy.run_path(str(EXAMPLE))["simulate"]


@pytest.fixture(scope="module")
def crossing(simulate):
    return simulate()


def test_replay_is_reproducible_and_json_ready(simulate, crossing):
    assert json.loads(json.dumps(crossing, allow_nan=False)) == simulate(seed=42)
    assert len(crossing["frames"]) == 31
    for frame in crossing["frames"]:
        assert len(frame["sources"]) == len(frame["clouds"])
        for model in TRACKERS:
            for method in ("centroid", "shape"):
                result = frame[model][method]
                assigned = [j for j in result["assignments"] if j is not None]
                assert len(assigned) == len(set(assigned))
                assert all(0 <= j < len(frame["clouds"]) for j in assigned)
                tracks = np.array(result["tracks"])
                assert tracks.shape == (2, 5)
                assert np.all(tracks[:, 3:] > 0)


@pytest.mark.parametrize("method", ["centroid", "shape"])
def test_trackers_share_initial_ellipses_but_score_their_own_tracks(crossing, method):
    frames = crossing["frames"]
    initial = frames[0]["qkf"][method]
    histories = []
    truth = np.array([frame["truth"] for frame in frames])
    for model in TRACKERS:
        assert frames[0][model][method]["assignments"] == initial["assignments"]
        tracks = np.array([frame[model][method]["tracks"] for frame in frames])
        np.testing.assert_allclose(tracks[0], initial["tracks"], atol=1e-4)
        assert all(not np.allclose(tracks, prior) for prior in histories)
        histories.append(tracks)

        scores = crossing["metrics"][model][method]
        distances = np.linalg.norm(tracks[:, :, :2] - truth[:, :, :2], axis=-1)
        assert scores["rmse"] == pytest.approx(np.sqrt(np.mean(distances**2)), abs=5e-5)
        shape_errors = [
            extent_wasserstein_distance(
                extent_matrix_from_shape(track[2:]),
                extent_matrix_from_shape(target[2:]),
            )
            for track, target in zip(
                tracks.reshape(-1, 5), truth.reshape(-1, 5), strict=True
            )
        ]
        assert scores["shape_error"] == pytest.approx(np.mean(shape_errors), abs=5e-5)


def test_shape_rejects_clutter_and_resolves_default_crossing(crossing):
    frames = crossing["frames"]
    assert all(f["qkf"]["centroid"] == f["qkf"]["shape"] for f in frames[:14])
    dropout, overlap = frames[14:16]
    assert 0 not in dropout["sources"]
    prediction = dropout["qkf"]["shape"]
    assert prediction["assignments"][0] is None
    assert prediction["tracks"][0][:2] != frames[13]["qkf"]["shape"]["tracks"][0][:2]
    assert overlap["truth"][0][:2] == overlap["truth"][1][:2]
    qkf = overlap["qkf"]
    assert [overlap["sources"][j] for j in qkf["shape"]["assignments"]] == [0, 1]
    assert [overlap["sources"][j] for j in qkf["centroid"]["assignments"]] == [1, 0]

    centroid = crossing["metrics"]["qkf"]["centroid"]
    shape = crossing["metrics"]["qkf"]["shape"]
    assert centroid["clutter"] == 1
    assert shape["clutter"] == shape["wrong"] == 0
    assert shape["misses"] == 1
    assert shape["rmse"] < centroid["rmse"]


def test_clean_removes_only_dropout_and_clutter(simulate, crossing):
    clean = simulate("clean")
    for frame, control in zip(crossing["frames"], clean["frames"], strict=True):
        assert frame["truth"] == control["truth"]
        assert sorted(control["sources"]) == [0, 1]
        for j, source in enumerate(frame["sources"]):
            if source is not None:
                index = control["sources"].index(source)
                assert frame["clouds"][j] == control["clouds"][index]


def test_similar_objects_can_confuse_shape_association(simulate):
    similar = simulate("similar")
    assert all(f["truth"][0][2:] == f["truth"][1][2:] for f in similar["frames"])
    assert similar["metrics"]["qkf"]["shape"]["wrong"] > 0


def test_velocity_uncertainty_keeps_noisy_tracks_in_gate_at_startup(simulate):
    replay = simulate("noisy", seed=0)
    for method in ("centroid", "shape"):
        assert all(
            None not in f["qkf"][method]["assignments"] for f in replay["frames"][:4]
        )


def test_unknown_preset_is_rejected(simulate):
    with pytest.raises(ValueError, match="preset"):
        simulate("unknown")


def test_standalone_replay_contains_the_computed_runs(crossing):
    example = runpy.run_path(str(EXAMPLE))
    html = example["render_html"]()
    payload = html.split('<script type="application/json" id="data">', 1)[1]
    runs = json.loads(payload.split("</script>", 1)[0])
    assert runs["crossing"] == crossing
    assert set(runs) == set(example["PRESETS"])
    assert set(example["TRACKERS"]) == set(TRACKERS)
    for model in TRACKERS:
        assert f'<option value="{model}"' in html
    for name in runs:
        assert f'<option value="{name}">' in html
        assert runs[name]["preset"] == name
        assert set(runs[name]["metrics"]) == set(TRACKERS)
    assert "<script src=" not in html
