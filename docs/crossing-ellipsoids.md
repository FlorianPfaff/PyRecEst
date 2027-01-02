# Two crossing ellipsoids in 3D

Can you tell whether two objects cross at the same height? Choose
**Overpass**, select **Jump to crossing**, then switch from **Top** to
**Front**. At scan 15 the centers line up in the top view but are 3 m
apart vertically. Drag the scene to rotate it. The trackers use all three
coordinates in every view.

[Open the full replay](assets/crossing-ellipsoids.html) ·
[View the Python example](https://github.com/FlorianPfaff/PyRecEst/blob/main/examples/basic/crossing_ellipsoids.py) ·
[Try the 2D version](flagship-example.md)

<iframe id="ellipsoid-replay" title="Interactive replay of two crossing ellipsoids in 3D" src="../assets/crossing-ellipsoids.html" style="width: 100%; height: 1100px; border: 0"></iframe>

## What happens at the crossing?

In **Clutter + missed detection**, the true centers coincide at scan 15.
Step back to scan 14. Track A has no detection, and a false cloud appears
near the crossing. With the default seed of 42, all three trackers accept
clutter with **Center only** and swap assignments on the next scan.
**Center + shape** lets track A continue on prediction and matches both
clouds correctly at the crossing.

Try **Clean crossing** to remove clutter and restore the missing detection.
**Identical shapes** removes the difference in size and orientation, and
**Higher sensor noise** increases the noise standard deviation from 0.08 m
to 0.28 m per coordinate. One seeded run illustrates how a decision can
change. It cannot establish a general ranking of trackers.

## Compare the trackers

Select **Trackers** in the table to hold the matching rule fixed. Choose
**Association rules** to hold the tracker fixed. Click any row name to see
its estimates at the current scan. Each run starts from the first scan.

- **MEM-QKF** updates orientation and semi-axis lengths separately.
- **MEM-EKF\*** retains correlations between errors in orientation and
  semi-axis lengths.
- **MEM-RBPF** uses 128 orientation particles per track and estimates the
  semi-axis lengths conditionally on each particle.

These are experimental 3D trackers. The
[MEM-EKF* tutorial](mem-ekf-star-3d.md) and
[MEM-QKF and MEM-RBPF tutorial](mem-qkf-rbpf-3d.md) explain the rotation
and covariance conventions.

## What the simulation assumes

The sensor supplies **separate, unlabeled clouds** even during overlap.
Each cloud contains 28 points sampled uniformly inside an ellipsoid with
independent Gaussian measurement noise. The two tracks start from the
observed centers and sample covariances. They predict motion at constant
velocity. All six runs see the same shuffled detections. The simulator
uses the source labels only for display and scoring.

**Center only** scores the squared Mahalanobis distance between an observed
centroid and a predicted center. **Center + shape** adds a penalty for the
difference between the observed and predicted point covariances. For a
uniform solid ellipsoid the point covariance is one fifth of the extent
matrix before adding sensor noise. Both rules reject costs above 36 and
solve a one-to-one assignment. Adding the penalty can reject more pairs.
Both rules update each matched track with all points in its assigned cloud.

The shaded surfaces show the estimates and the dashed outlines show the
true ellipsoids. **Center RMSE** measures position error relative to each
track's original object. **Shape error** averages the Gaussian Wasserstein
distance between the estimated and true extent matrices after aligning the
centers. Scores cover both tracks and all 31 scans. A swapped pair counts
as two wrong-target updates. **No update** includes correctly handled misses.

## Run it locally

From a checkout with PyRecEst installed, use the NumPy backend. The script
precomputes all five scenes and writes an offline replay. To try new
observations, pass a different nonnegative seed.

```bash
python examples/basic/crossing_ellipsoids.py --output ellipsoids.html
python examples/basic/crossing_ellipsoids.py --seed 17 --output another-3d-run.html
```
