# Release Process

Use release changes as small, reviewable PRs whenever possible.

## Recommended PR Split

| PR type            | Typical contents                                             |
|--------------------|--------------------------------------------------------------|
| Packaging          | Version metadata, dependency ranges, wheel/sdist checks.     |
| Backend contract   | Capability matrix updates, backend-specific tests, docs.     |
| Numerical behavior | Validation helpers, algorithmic changes, invariant tests.    |
| Documentation      | Tutorials, examples, compatibility dashboard, release notes. |
| Benchmarks         | ASV or JSON benchmark updates.                               |

## Release Notes

Generate a first draft from commit subjects:

```bash
python scripts/generate_release_notes.py v2.2.1..HEAD --output RELEASE_NOTES.md
```

Then edit the draft to emphasize user-facing changes, backend-support changes,
deprecations, dependency changes, and known limitations.

## Automatic publication

Merge the version change in `pyproject.toml` into `main`. On each push to
`main`, the release workflow checks the version on that exact commit. An
ordinary push with an existing tag skips the build. For a new version the
workflow generates notes, builds both distributions and runs `twine check`
before tagging. GitHub publishes the release once the wheel, source archive
and checksums have uploaded.

**Publish to PyPI** listens for the release workflow to finish on `main`.
GitHub uses the upstream run's head branch for this filter, so a workflow
triggered by a closed pull request would report the source branch instead.
Automatic uploads require a successful run, a fresh release, and a tag that
points to the triggering commit. A manual dry run skips publication.

## Recovering an interrupted release

1. If the build, tagging or GitHub upload failed, rerun the original release
   workflow on its original commit. A retry can reuse that commit's tag and
   resume its draft. A different commit cannot move the tag or replace the
   draft. Published GitHub assets stay untouched.
2. If the GitHub release is complete, check for an active PyPI run. Once it
   has stopped, retry **Publish to PyPI** on `main` with the exact
   `release_tag` and `target_index` set to `pypi`. The workflow verifies the
   release files and uploads only missing distributions. A mismatched digest
   or yanked file stops publication. Investigate before releasing a new version.
3. If only installation failed, run **Post-release install smoke test** with
   the published `version`. This leaves the release and index untouched.

## Post-release Checks

After a successful production upload, the publisher installs the exact wheel
from PyPI on Python 3.11 through 3.14 and checks a Kalman filter estimate.
It retries briefly while PyPI updates. TestPyPI, dry runs and skipped uploads
do not start these checks. A manual smoke test without a version uses the
latest PyPI release.

Run `python scripts/check_release_consistency.py --remote` to compare the
GitHub release, PyPI and `pyproject.toml`. Also verify the GitHub tag and run
the README example and scenario zoo smoke tests in a fresh environment.
