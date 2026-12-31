"""Publish the tested distributions, resuming only drafts for this exact commit."""

import hashlib
import json
import os
import subprocess
from pathlib import Path


def _read(*args: str) -> str:
    return subprocess.check_output(args, encoding="utf-8").strip()


def _run(*args: str) -> None:
    subprocess.run(args, check=True)


def _release(version: str) -> dict | None:
    # The by-tag endpoint can miss drafts. Include all pages and fail on API errors.
    result = _read(
        "gh",
        "api",
        "--paginate",
        "repos/{owner}/{repo}/releases?per_page=100",
        "--jq",
        f".[] | select(.tag_name == {json.dumps(version)}) | {{draft, target_commitish}}",
    )
    return json.loads(result) if result else None


def publish(version: str, commit: str) -> None:
    if _read("git", "rev-parse", "HEAD") != commit:
        raise RuntimeError("The checkout does not match the release commit")
    release = _release(version)
    if release:
        if not release["draft"]:
            print(f"Release {version} is already published. Leaving its assets intact.")
            return
        if release["target_commitish"] != commit:
            raise RuntimeError(f"Draft {version} belongs to another commit")

    dist = Path("dist")
    wheel = dist / f"pyrecest-{version}-py3-none-any.whl"
    source = dist / f"pyrecest-{version}.tar.gz"
    checksums = dist / "SHA256SUMS.txt"
    checksums.write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in (wheel, source)
        ),
        encoding="utf-8",
    )
    assets = [str(path) for path in (wheel, source, checksums)]
    if not Path("RELEASE_NOTES.md").is_file():
        raise FileNotFoundError("RELEASE_NOTES.md")

    # A non-forced push is idempotent for our own tag and rejects a different SHA.
    _run("git", "push", "origin", f"{commit}:refs/tags/{version}")
    notes = ["--title", f"Release {version}", "--notes-file", "RELEASE_NOTES.md"]
    if release:
        _run("gh", "release", "upload", version, "--clobber", *assets)
        _run("gh", "release", "edit", version, "--draft=false", *notes)
    else:
        # With assets, gh stages a draft and only publishes after the uploads succeed.
        _run(
            "gh",
            "release",
            "create",
            version,
            "--verify-tag",
            "--target",
            commit,
            *notes,
            *assets,
        )


if __name__ == "__main__":
    publish(os.environ["VERSION"], os.environ["GITHUB_SHA"])
