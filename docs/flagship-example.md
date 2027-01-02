# Two crossing extended objects

Two rotating ellipses meet at scan 15. Can a tracker tell them apart when
their centers coincide? Choose **Jump to crossing** and switch between
**Center only** and **Center + shape**. Then change **Tracker** to see how
each tracker fits the same point clouds.

[Open the full replay](assets/crossing.html) ·
[View the Python example](https://github.com/FlorianPfaff/PyRecEst/blob/main/examples/basic/crossing_extended_objects.py) ·
[Try the 3D version](crossing-ellipsoids.md)

<iframe id="crossing-replay" title="Interactive replay of two crossing extended objects" src="../assets/crossing.html" style="width: 100%; height: 820px; border: 0"></iframe>

## What to look for

The solid ellipses show the two estimates. Track A starts on the left,
track B on the right. Dashed outlines show the true objects. Circles and
squares mark returns assigned to A and B respectively. White points are
unassigned. Step back to scan 14 to see how a missed detection changes
the next decision. Turn off **Auto zoom** to keep a fixed scale.

| Scene                          | What changes                                                                              |
|--------------------------------|-------------------------------------------------------------------------------------------|
| Clutter and a missed detection | A disappears at scan 14. A false cloud arrives in scans 7, 14 and 23.                     |
| Clean crossing                 | A stays visible and the false clouds are removed. The other target returns stay the same. |
| Identical shapes               | Both objects have the same size and orientation at every scan.                            |
| Higher sensor noise            | The standard deviation of each coordinate rises from 0.08 m to 0.28 m.                    |

With seed 42 in the first scene, matching by center assigns each track
the other object's cloud at scan 15. Adding shape resolves that ambiguity.
Try **Identical shapes** at the same scan. Sampling noise can make the
shape comparison favor the wrong pairing. A single replay illustrates a
failure mode and cannot establish which rule performs better in general.

Try **Higher sensor noise** with **Center + shape**. Compare the solid
and dashed outlines as you switch trackers. The centers can look almost
identical even when the estimates of size and orientation differ.

## What changes between trackers

Each combination of tracker and matching rule runs from the first scan.
Switching shows the selected run at the current scan. All three trackers
start from the same observed centers and ellipses, predict motion at
constant velocity and use the same sensor noise covariance. Each models
uncertainty in the object's shape differently.

- **MEM-QKF** (`MEMQKFTracker`) updates the ellipse from the full cloud in
  one batch.
- **MEM-EKF\*** (`MEMEKFStarTracker`) updates the ellipse one point at a
  time, accounting for uncertainty in orientation and semi-axis lengths.
- **Random matrix (GIW)** (`FactorizedGIWRandomMatrixTracker`) represents
  size and orientation with an extent matrix. The factorized Gaussian
  inverse-Wishart model estimates this matrix alongside position and velocity.

## How matching works

The sensor supplies **separate, unlabeled clouds**, even during overlap.
Each detection consists of 16 points sampled uniformly inside an ellipse,
with independent Gaussian noise added to both coordinates. The simulator
shuffles the clouds before matching. The source labels are used only to
score and display the result. Separating a merged cloud is outside this
example's scope.

Both rules update the selected tracker with every point in the assigned
cloud. The rules differ in how they score a possible match.

- **Center only** scores the squared Mahalanobis distance between a cloud's
  centroid and the predicted center. The covariance combines the predicted
  position uncertainty with a nominal centroid standard deviation of 0.25 m
  per coordinate.
- **Center + shape** adds a penalty for the difference between the observed
  and predicted point covariances. The predicted covariance is one quarter
  of the ellipse extent matrix plus sensor noise covariance. The penalty
  uses a Gaussian approximation and is invariant to a 180° axis flip.

The example rejects pairs costing more than 25 and solves a one-to-one
assignment. An unmatched track keeps its prediction. The number of tracks
stays fixed at two. A shared cost threshold can reject more pairs when
the shape penalty is included.

## How to read the scores

Choose **Trackers** to hold the matching rule fixed or **Association rules**
to hold the tracker fixed. Select a row by name to show its replay.
The table summarizes the **whole run**.

**Center RMSE** is the root mean squared distance in meters between each
estimated center and its original target over both tracks and all scans.
**Shape error** measures differences in size and orientation after aligning
the centers. It averages the Gaussian Wasserstein distance between estimated
and true extent matrices in meters. Lower values indicate a closer fit for
both scores.

**Wrong target** counts individual updates using the other object's cloud.
A swapped pair counts twice.
**Clutter used** counts updates from false clouds. **No update** counts
predictions without an assigned cloud, including correctly handled misses.

## Run it locally

From a checkout with PyRecEst installed, use the default NumPy backend.
The script writes a self-contained HTML file that works offline. Pass a
different nonnegative seed to generate new observations for all four scenes.

```bash
python examples/basic/crossing_extended_objects.py --output crossing.html
python examples/basic/crossing_extended_objects.py --seed 17 --output another-crossing.html
```

For related material, see the [scenario zoo](scenario-zoo.md), the
[backend API matrix](backend-api-matrix.md) and the
[3D ellipsoid tracking tutorial](mem-qkf-rbpf-3d.md).
