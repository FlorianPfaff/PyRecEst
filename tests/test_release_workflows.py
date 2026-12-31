"""Check the GitHub Actions handoff without creating a release."""

from pathlib import Path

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
