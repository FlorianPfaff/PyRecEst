# Spatial extended-object Monte Carlo benchmark

Use the benchmark and tests in this directory with the source revision pinned
in the validation workflow. GitHub Actions runs the unit/integration suite,
a four-filter smoke test and a 30-return pilot. From the repository root:

```sh
PYRECEST_BACKEND=numpy python -m pytest -q -rs benchmarks/spatial_mem/test_mem_3d_monte_carlo.py
PYRECEST_BACKEND=numpy python benchmarks/spatial_mem/mem_3d_monte_carlo.py \
  --runs 5 --steps 30 --measurements 30 \
  --scenarios static known-turn unknown-turn unknown-initial near-axisymmetric near-sphere \
  --require-pinned --out /tmp/spatial-mem-pilot
```

Install PyRecEst from the clean pinned checkout, as the workflow does, before
running with `--require-pinned`. Use a new output directory. The methods share
the same generated measurements within a scenario and trial. GWD and extent
errors use common physical coordinates; normalized NEES is computed in the
six independent extent coordinates without jitter or a pseudoinverse. Invalid
diagnostics and tracker failures remain visible in the output and exit status.

## RBPF reporting

For MEM-RBPF, posterior-mean extent scores and covariance-based diagnostics
use the weighted filtering posterior before systematic resampling. The
benchmark adapter leaves resampling, carried particles, native point estimates
and random-number advancement unchanged. The scan output distinguishes
`ess_pre_resample` (before resampling), `ess` (on the retained cloud) and
`rbpf_unique_retained_rotations` (exact distinct rotations in that cloud).
A high retained ESS can coexist with very few distinct rotations.

This fixes how diagnostics are measured, not the unknown-turn dynamics.
A finite NEES is not evidence that the tracker is well calibrated. Sparse
scans that the factorized GIW does not support are skipped only in the
integration tests; benchmark accounting is not changed.
