# Positioning In The Python Ecosystem

PyRecEst brings recursive Bayesian estimation to problems where motion,
orientation and shape are uncertain. A useful starting point is to ask what
the state represents and how a sensor observes it.

## Directional estimation and libDirectional

Headings of 359° and 1° are two degrees apart. On the rotation group SO(3),
the unit quaternions `q` and `-q` represent the same orientation. The choice
of [distribution](distribution-taxonomy.md) lets a filter respect these
properties. For example, `WrappedNormalFilter` handles periodic headings
and `SO3BinghamDistribution` assigns equal density to either quaternion
representation of a rotation.

Many PyRecEst classes follow the structure and algorithms of the MATLAB
library [libDirectional](https://github.com/libDirectional/libDirectional).
When moving an estimator to Python, check the [array shapes and coordinate
conventions](conventions.md) for your state and measurements.

## Choosing between PyRecEst and Stone Soup

Both libraries support multi-target tracking. [Stone Soup](https://github.com/dstl/Stone-Soup)
is a good starting point for assembling a tracking system from sensor models,
data association, track initiation and deletion. It also provides
[angle types and weighted circular means](https://github.com/dstl/Stone-Soup/blob/v1.9.1/stonesoup/types/angle.py#L169-L233).

Consider a sensor that returns several points per object. Stone Soup's
[extended object example in version 1.9.1](https://github.com/dstl/Stone-Soup/blob/v1.9.1/docs/examples/eot/extended_object_tracking_example.py#L236-L253)
clusters points and passes their centroids to a tracker. If you also need
shape estimates, PyRecEst can use the spread of the points assigned to
each object. Try [two crossing extended objects](flagship-example.md) in
2D or compare [random matrix tracking](advanced-tracking.md) with the
experimental [3D ellipsoid filters](mem-qkf-rbpf-3d.md). The latter estimate
the center, orientation and three semi-axis lengths of one object from
associated points.

One possible integration would use Stone Soup to associate clusters with
tracks and pass each cluster's original points to a PyRecEst shape tracker
for that track. You would need to write the adapter, including the mapping
of track IDs, timestamps, coordinate frames and measurement arrays.

## Choosing a numerical backend

Start with NumPy for the broadest coverage, especially for SciPy-based
algorithms. For PyTorch or JAX applications, check the
[backend API matrix](backend-api-matrix.md) for each operation. Some
implementations convert data to NumPy. Check [backend limitations](backend-compatibility.md)
before relying on gradients, GPU execution or JAX compilation.
