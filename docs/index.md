# PyRecEst Documentation

## Bayesian Estimation of Motion, Orientation and Shape

PyRecEst is a Python library for recursive Bayesian estimation on Euclidean
spaces and manifolds. Its directional distributions and filters draw on
[libDirectional](https://github.com/libDirectional/libDirectional).

Explore two crossing objects in your browser. Compare how three trackers
estimate position and shape in [2D](flagship-example.md) or rotate the
[3D replay](crossing-ellipsoids.md) to see whether the objects pass at
different heights.

## Start Here

Follow [Getting started](getting-started.md) to install PyRecEst, then
[choose an API](choosing-an-api.md) for your problem.

| What do you want to estimate?        | Where to start                                                                                                                                                         |
|--------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Position and velocity                | [Write a filter loop](tutorials/write-a-filter-loop.md) or [run a multi-target tracker](tutorials/run-a-tracker.md).                                                   |
| A heading, a direction or a rotation | [Choose a distribution](distribution-taxonomy.md) on the circle, the sphere or the rotation group SO(3). See [coordinate conventions](conventions.md).                 |
| A 2D ellipse or 3D ellipsoid         | Try [random matrix tracking](advanced-tracking.md) or explore the experimental 3D trackers [MEM-EKF*](mem-ekf-star-3d.md), [MEM-QKF and MEM-RBPF](mem-qkf-rbpf-3d.md). |

NumPy is the default backend. Check [backend compatibility](backend-compatibility.md)
and the [backend API matrix](backend-api-matrix.md) for PyTorch and JAX support
before choosing [optional dependencies](install-footprint.md).

## Current Documentation Scope

- Follow the [tutorials](tutorials/index.md) or run the [examples](examples.md)
  to try filters, trackers and evaluation tools.
- Use the [CLI](cli.md) to run a [reproducible scenario](scenario-zoo.md)
  and compare results with expected outputs.
- Check which [diagnostics](diagnostics.md) describe innovations, particle
  weights and measurement associations.
- Browse the [API overview](api-overview.md) and [reference](reference/index.md)
  for distributions, filters, smoothers, samplers and evaluation functions.
- Read about [PyRecEst in the Python ecosystem](ecosystem.md) and find the
  [project name and citation title](public-identity.md).
