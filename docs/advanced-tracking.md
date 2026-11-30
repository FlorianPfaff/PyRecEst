# Advanced Tracking Notes

Advanced tracking workflows should make state, measurement-set, and association
semantics explicit before exposing a new example or public API.

Each advanced tracker example should document:

1. state vector layout and units;
2. measurement-set shape and missed-detection representation;
3. clutter model and gating configuration;
4. association output type and interpretation;
5. backend assumptions, especially NumPy/SciPy-only assignment paths;
6. evaluation metrics such as cardinality error, localization error, and track continuity.

Use small deterministic measurement sets for CI smoke tests. Assert stable
properties such as number of tracks, selected associations, finite log-likelihoods,
and diagnostic container shapes.

## Nonparametric cardinality priors

`pyrecest.tracking.nonparametric_cardinality` provides small Dirichlet-process
and Pitman--Yor-process prior utilities for target-generated cluster counts. They
are intentionally not complete trackers. Instead, they expose reusable prior
terms that can be multiplied with measurement likelihoods, survival probabilities,
and clutter alternatives inside a tracker-specific association or birth model.

For current cluster sizes `n_1, ..., n_K`, `PitmanYorCardinalityPrior` returns
Chinese-restaurant-process probabilities

```text
P(existing k) = (n_k - d) / (theta + n)
P(new cluster) = (theta + d K) / (theta + n)
```

where `n = sum_k n_k`, `theta` is the strength parameter, and `d` is the discount
parameter. `DirichletProcessCardinalityPrior` is the `d = 0` special case. A
positive discount gives heavier prior mass to high cluster counts and is useful
for prior-predictive checks in scenarios with many short-lived, bursty, or rare
target-generated clusters.

Keep the interpretation narrow: the cluster-count PMF is a prior over occupied
exchangeable clusters after a given number of target-generated observations, not
a full random-finite-set posterior over live targets. A multitarget tracker still
needs explicit survival, missed-detection, clutter, and measurement-likelihood
models.

## Three-dimensional random-matrix tracking

Both `RandomMatrixTracker` and `FactorizedGIWRandomMatrixTracker` support
three-dimensional measurement and extent matrices. For a constant-velocity
state ordered as `[px, py, pz, vx, vy, vz]`, use a 6-by-6 kinematic covariance,
a 3-by-6 position measurement matrix, a 3-by-3 SPD extent matrix, and scans of
shape `(3, N)`. Both update implementations currently require at least four
detections per scan. Skip the update for missed detections.

The simple tracker models measurement covariance as extent plus sensor noise.
The factorized tracker represents the extent mean as
`extent_scale / (extent_dof - 2*d - 2)` (so `extent_dof > 8` in 3D).
It supports a known 3-by-3 extent transformation in prediction and a
configurable measurement spread factor. When the extent represents squared
geometric semi-axes and measurement sources are uniform inside a solid
ellipsoid, use `measurement_spread_factor=0.2` in the factorized tracker.
The default of 1.0 is unchanged; do not apply the 0.2 factor twice.

Use `get_surface_points(n)` to extract an `(n, 3)` array of deterministic
ellipsoid boundary points. The samples have approximately uniform directions
on the unit sphere before transformation, not uniform surface area on the
ellipsoid. If the kinematic state has more than three entries, supply
`kinematic_state_to_pos_matrix` (or perform an update with the position
measurement matrix) before extracting points. The existing
`get_contour_points(n)` method remains planar. For an extent representing
measurement-source covariance of a uniform solid ellipsoid rather than its
geometric squared semi-axes, use `scaling_factor=sqrt(5)` to obtain the
geometric surface. The 3D plot method uses the same squared-axis convention.

A deterministic, single-object, clutter-free example is available at
`examples/basic/random_matrix_tracking_3d.py`. Run it from the repository root:

```bash
PYTHONPATH=src python examples/basic/random_matrix_tracking_3d.py
```
