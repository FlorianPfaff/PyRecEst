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
`main`, the release workflow checks that exact commit for an untagged version.
If the tag already exists, it skips the build. Otherwise it tags the commit
and attaches the wheel, source archive, and checksums to a GitHub release.

**Publish to PyPI** listens for the release workflow to finish on `main`.
GitHub uses the upstream run's head branch for this filter, so a workflow
triggered by a closed pull request would report the source branch instead.
Automatic uploads require a successful run, a fresh release, and a tag that
points to the triggering commit. A manual dry run skips publication.

If a GitHub release exists but the version is missing from PyPI, check for
an active publish run first. To retry, run **Publish to PyPI** on `main`
with the exact `release_tag` and `target_index` set to `pypi`. This uses
the existing release files and verifies their checksums before upload.

## Post-release Checks

After publishing, verify that the GitHub tag, GitHub release, PyPI version, and
`pyproject.toml` version all agree. Then install the published wheel in a fresh
environment and run the README example plus the scenario zoo smoke tests.
