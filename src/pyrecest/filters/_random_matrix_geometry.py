"""Internal geometry shared by the random-matrix trackers."""

from math import isfinite, pi
from operator import index

# pylint: disable=no-name-in-module,no-member
from pyrecest.backend import cos, linalg, linspace, sin, sqrt, stack


def ellipsoid_surface_points(state, position_matrix, extent, n, scaling_factor):
    """Map deterministic Fibonacci-sphere directions onto an SPD ellipsoid."""
    n = index(n)
    if n < 1:
        raise ValueError("n must be a positive integer.")
    scaling_factor = float(scaling_factor)
    if not isfinite(scaling_factor) or scaling_factor <= 0.0:
        raise ValueError("scaling_factor must be finite and positive.")
    if extent.shape != (3, 3):
        raise ValueError("get_surface_points requires a 3D extent matrix.")

    center = state if position_matrix is None else position_matrix @ state
    if center.shape != (3,):
        raise ValueError("get_surface_points requires a three-dimensional position.")

    # X = L L.T, so L maps unit vectors to the boundary of X.
    factor = linalg.cholesky(extent)
    start = factor[0, 0] * 0.0
    i = linspace(start, start + float(n - 1), n, dtype=factor.dtype)
    z = 1.0 - 2.0 * (i + 0.5) / n
    phi = (pi * (3.0 - 5.0**0.5)) * i
    radius = sqrt(1.0 - z * z)
    directions = stack((radius * cos(phi), radius * sin(phi), z), axis=0)
    return (center[:, None] + scaling_factor * (factor @ directions)).T
