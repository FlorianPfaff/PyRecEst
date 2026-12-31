"""Check the GitHub Actions handoff without creating a release."""

import hashlib
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _workflow(filename):
    # BaseLoader keeps the GitHub Actions key "on" as a string.
    source = (WORKFLOWS / filename).read_text(encoding="utf-8")
    return yaml.load(source, Loader=yaml.BaseLoader)


def test_release_and_publisher_use_the_same_main_commit():
    release = _workflow("tags-and-publishing.yml")
    publisher = _workflow("publish-to-pypi.yml")
    trigger = publisher["on"]["workflow_run"]

    # A pull_request run carries its source branch, even after a merge.
    assert release["on"]["push"]["branches"] == trigger["branches"] == ["main"]
    assert release["name"] in trigger["workflows"]
    assert "completed" in trigger["types"]
    for job in release["jobs"].values():
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["ref"] == "${{ github.sha }}"


def test_publish_gate_checks_the_tag_selected_for_upload():
    publisher = _workflow("publish-to-pypi.yml")
    resolve = publisher["jobs"]["resolve"]
    gate = next(step for step in resolve["steps"] if step.get("id") == "gate")
    assert gate["env"]["RELEASE_TAG"] == resolve["outputs"]["release_tag"]


def test_install_checks_follow_the_exact_production_upload():
    smoke = _workflow("post-release-smoke.yml")
    assert set(smoke["on"]) == {"workflow_call", "workflow_dispatch"}
    assert smoke["jobs"]["smoke"]["strategy"]["matrix"]["python-version"] == [
        "3.11",
        "3.12",
        "3.13",
        "3.14",
    ]
    job = _workflow("publish-to-pypi.yml")["jobs"]["smoke"]
    assert set(job["needs"]) == {"resolve", "publish"}
    assert job["uses"] == "./.github/workflows/post-release-smoke.yml"
    assert job["with"]["version"] == "${{ needs.resolve.outputs.version }}"
    assert "needs.publish.result == 'success'" in job["if"]
    assert "needs.resolve.outputs.target_index == 'pypi'" in job["if"]
    assert "needs.publish.outputs.uploaded == 'true'" in job["if"]


@pytest.mark.parametrize(
    "state", ["new", "partial", "complete", "mismatch", "yanked", "outage"]
)
def test_retry_selects_only_missing_distributions(tmp_path, monkeypatch, state):
    # Test the inline code so the privileged publisher never needs to check out a PR.
    steps = _workflow("publish-to-pypi.yml")["jobs"]["publish"]["steps"]
    run = next(step["run"] for step in steps if step.get("id") == "pending")
    code = run.removeprefix("python - <<'PY'\n").removesuffix("PY\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("INDEX", "pypi")
    monkeypatch.setenv("PACKAGE_NAME", "pyrecest")
    monkeypatch.setenv("VERSION", "1.0")
    dist = tmp_path / "dist"
    dist.mkdir()
    (tmp_path / "release-metadata").mkdir()
    names = ["pyrecest-1.0.tar.gz", "pyrecest-1.0-py3-none-any.whl"]
    for name in names:
        (dist / name).write_bytes(name.encode())

    def index(url, timeout):
        assert url == "https://pypi.org/pypi/pyrecest/1.0/json"
        if state in ("new", "outage"):
            status = 404 if state == "new" else 503
            raise urllib.error.HTTPError(url, status, "unavailable", {}, None)
        files = []
        for name in names if state == "complete" else names[:1]:
            digest = hashlib.sha256(name.encode()).hexdigest()
            files.append(
                {
                    "filename": name,
                    "digests": {"sha256": "wrong" if state == "mismatch" else digest},
                    "yanked": state == "yanked",
                }
            )
        return io.BytesIO(json.dumps({"urls": files}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", index)
    if state in ("mismatch", "yanked", "outage"):
        error = urllib.error.HTTPError if state == "outage" else SystemExit
        with pytest.raises(error):
            exec(code, {})
        assert not (tmp_path / "output").exists()
        return
    exec(code, {})
    expected = {"new": names, "partial": names[1:], "complete": []}[state]
    assert sorted(p.name for p in dist.iterdir()) == sorted(expected)
    assert (
        tmp_path / "output"
    ).read_text().strip() == f"upload={str(bool(expected)).lower()}"
