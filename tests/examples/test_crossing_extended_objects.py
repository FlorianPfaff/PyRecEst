"""Regression tests for the two-object association example."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrecest.backend import get_backend_name

pytestmark = pytest.mark.skipif(
    get_backend_name() != "numpy", reason="NumPy-only MEM-QKF example"
)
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
        for method in ("centroid", "shape"):
            assigned = [j for j in frame[method]["assignments"] if j is not None]
            assert len(assigned) == len(set(assigned))
            assert all(0 <= j < len(frame["clouds"]) for j in assigned)
            tracks = np.array(frame[method]["tracks"])
            assert tracks.shape == (2, 5)
            assert np.all(tracks[:, 3:] > 0)


def test_shape_rejects_clutter_and_resolves_default_crossing(crossing):
    frames = crossing["frames"]
    assert all(f["centroid"] == f["shape"] for f in frames[:14])
    dropout, overlap = frames[14:16]
    assert 0 not in dropout["sources"]
    assert dropout["shape"]["assignments"][0] is None
    assert dropout["shape"]["tracks"][0][:2] != frames[13]["shape"]["tracks"][0][:2]
    assert overlap["truth"][0][:2] == overlap["truth"][1][:2]
    assert [overlap["sources"][j] for j in overlap["shape"]["assignments"]] == [0, 1]
    assert [overlap["sources"][j] for j in overlap["centroid"]["assignments"]] == [1, 0]

    centroid = crossing["metrics"]["centroid"]
    shape = crossing["metrics"]["shape"]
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
    assert similar["metrics"]["shape"]["wrong"] > 0


def test_velocity_uncertainty_keeps_noisy_tracks_in_gate_at_startup(simulate):
    replay = simulate("noisy", seed=0)
    for method in ("centroid", "shape"):
        assert all(None not in f[method]["assignments"] for f in replay["frames"][:4])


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
    for name in runs:
        assert f'<option value="{name}">' in html
        assert runs[name]["preset"] == name
    assert "<script src=" not in html
