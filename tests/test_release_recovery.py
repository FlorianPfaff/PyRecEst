"""Exercise GitHub release recovery without remote writes."""

import json
import subprocess

import pytest

from scripts import create_github_release as release


@pytest.fixture
def commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "RELEASE_NOTES.md").write_text("Notes")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "pyrecest-1.0.tar.gz").write_bytes(b"source")
    (dist / "pyrecest-1.0-py3-none-any.whl").write_bytes(b"wheel")
    calls = []
    monkeypatch.setattr(
        release, "_read", lambda *args: "sha" if args[0] == "git" else ""
    )
    monkeypatch.setattr(release, "_run", lambda *args: calls.append(args))
    return calls


def test_no_tag_until_both_files_are_ready(commands, tmp_path):
    (tmp_path / "dist" / "pyrecest-1.0.tar.gz").unlink()
    with pytest.raises(FileNotFoundError):
        release.publish("1.0", "sha")
    assert not commands


def test_create_after_build_or_retry_with_own_tag(commands, tmp_path):
    release.publish("1.0", "sha")
    assert commands[0] == ("git", "push", "origin", "sha:refs/tags/1.0")
    assert commands[1][:4] == ("gh", "release", "create", "1.0")
    assert "--verify-tag" in commands[1]
    assert len((tmp_path / "dist" / "SHA256SUMS.txt").read_text().splitlines()) == 2


def test_retry_resumes_only_own_draft(commands, monkeypatch):
    draft = {"draft": True, "target_commitish": "other"}
    monkeypatch.setattr(release, "_release", lambda version: draft)
    with pytest.raises(RuntimeError, match="another commit"):
        release.publish("1.0", "sha")
    assert not commands
    draft["target_commitish"] = "sha"
    release.publish("1.0", "sha")
    assert commands[1][:4] == ("gh", "release", "upload", "1.0")
    assert commands[2][:5] == ("gh", "release", "edit", "1.0", "--draft=false")


def test_published_release_never_changes(commands, monkeypatch):
    monkeypatch.setattr(
        release,
        "_read",
        lambda *args: "sha" if args[0] == "git" else json.dumps({"draft": False}),
    )
    release.publish("1.0", "sha")
    assert not commands


def test_rejected_tag_push_stops_release(commands, monkeypatch):
    def reject(*args):
        commands.append(args)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(release, "_run", reject)
    with pytest.raises(subprocess.CalledProcessError):
        release.publish("1.0", "sha")
    assert commands == [("git", "push", "origin", "sha:refs/tags/1.0")]
