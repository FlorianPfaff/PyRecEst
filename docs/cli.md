# Command Line Interface

PyRecEst provides a small CLI for environment inspection and reproducible
scenario runs.

```bash
pyrecest info
pyrecest backends
pyrecest run-scenario scenarios/linear_gaussian_cv_1d/config.toml
```

`pyrecest info` prints JSON with the installed PyRecEst version, active backend,
Python version, platform, and selected dependency versions. This is useful in bug
reports.

`pyrecest backends` prints the machine-readable backend capability metadata.

`pyrecest run-scenario` runs a TOML scenario and can compare the results
against an `expected.json` file.

```bash
pyrecest run-scenario scenarios/linear_gaussian_cv_1d/config.toml \
  --expected scenarios/linear_gaussian_cv_1d/expected.json \
  --tolerance 1e-8
```

Provide at least one comparison in `final_estimate`, `metrics`, or `diagnostics`.
You can check just a subset of the metrics or diagnostics. For example,
`{"diagnostics": {"seed": 12345}}` checks only the simulation seed.
The optional `tolerance` field sets the absolute tolerance for each estimate
component and numeric scalar fields. The default is `1e-8`, and the command-line
option takes precedence.

A mismatch returns exit code 1. Unknown top-level fields or files with no
comparisons return exit code 2.
