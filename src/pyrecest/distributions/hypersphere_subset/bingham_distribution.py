# pylint: disable=redefined-builtin,no-name-in-module,no-member
from functools import lru_cache

import numpy as _np
from pyrecest.backend import (
    abs,
    all,
    argsort,
    array,
    concatenate,
    diag,
    exp,
    eye,
    is_floating,
    isfinite,
    linalg,
    max,
    sum,
    to_numpy,
    zeros,
)
from scipy.integrate import quad_vec
from scipy.optimize import fsolve
from scipy.special import i0e, i1e

from .abstract_hyperspherical_distribution import AbstractHypersphericalDistribution


def _as_numpy_vector(values):
    try:
        values = to_numpy(values)
    except AttributeError:
        pass
    return _np.asarray(values, dtype=float).reshape(-1)


def _cache_key(values):
    return tuple(float(value) for value in _as_numpy_vector(values))


def _validate_positive_sample_count(n) -> int:
    count_array = _np.asarray(n)
    if count_array.ndim != 0:
        raise ValueError("n must be a scalar integer")

    count = count_array.item()
    if isinstance(count, (bool, _np.bool_)):
        raise ValueError("n must be an integer, not a boolean")

    try:
        count_int = int(count)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("n must be an integer") from exc

    try:
        is_exact_integer = count == count_int
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("n must be a finite integer") from exc
    if not bool(is_exact_integer):
        raise ValueError("n must be a finite integer")
    if count_int <= 0:
        raise ValueError("n must be positive")
    return count_int


def _as_python_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        return bool(value.item())
    return bool(value)


def _check_moment_dimension(n):
    if n not in (2, 3, 4):
        raise NotImplementedError(
            "Bingham normalizer derivatives are implemented for ambient "
            "dimensions 2, 3, and 4."
        )


@lru_cache(maxsize=4096)
def _calculate_F_and_dF_cached(Z_key):
    _check_moment_dimension(len(Z_key))
    Z = _np.asarray(Z_key, dtype=float)
    # Scaled Bessel functions absorb exp(-abs(t)). Restoring exp(abs(t))
    # in the exponent replaces each pair's mean by its maximum, avoiding
    # products of zero and infinity for highly concentrated distributions.
    z01 = _np.maximum(Z[0], Z[1])
    if Z.shape[0] == 2:
        exp_factor = _np.exp(z01)
        bessel_arg = (Z[0] - Z[1]) / 2
        bessel_0 = i0e(bessel_arg)
        bessel_1 = i1e(bessel_arg)
        shared_factor = 2 * _np.pi * exp_factor
        F = shared_factor * bessel_0
        dF = _np.array(
            [
                0.5 * shared_factor * (bessel_0 + bessel_1),
                0.5 * shared_factor * (bessel_0 - bessel_1),
            ]
        )
        return float(F), tuple(float(value) for value in dF)

    if Z.shape[0] == 3:
        # Reduce the S^2 integral to one dimension by integrating out the
        # azimuth analytically. With u = x_3 and r^2 = 1 - u^2,
        #
        #   F = integral exp(sum_i Z_i x_i^2) dS
        #
        # and dF_i = integral x_i^2 exp(sum_j Z_j x_j^2) dS. The azimuthal
        # integrals are expressed using I_0 and I_1.
        def integrand(u):
            u_squared = u * u
            u_comp = 1 - u_squared
            t01 = 0.5 * (Z[0] - Z[1]) * u_comp
            b01_0 = i0e(t01)
            b01_1 = i1e(t01)
            exp_factor = _np.exp(Z[2] * u_squared + z01 * u_comp)

            return _np.array(
                [
                    2 * _np.pi * exp_factor * b01_0,
                    _np.pi * exp_factor * u_comp * (b01_0 + b01_1),
                    _np.pi * exp_factor * u_comp * (b01_0 - b01_1),
                    2 * _np.pi * exp_factor * u_squared * b01_0,
                ]
            )

        # Adaptive quadrature can miss a narrow peak entirely. Split off
        # the region within 32 log units of the peak of the exponential.
        gap = Z[2] - z01
        points = None
        if _np.abs(gap) > 64:
            width = 32 / _np.abs(gap)
            p = _np.sqrt(1 - width if gap > 0 else width)
            points = [-p, p]
        values, _ = quad_vec(integrand, -1, 1, points=points)
        values = _np.asarray(values, dtype=float)
        return float(values[0]), tuple(float(value) for value in values[1:])

    z23 = _np.maximum(Z[2], Z[3])

    def integrand_4d(u):
        u_comp = 1 - u
        t01 = 0.5 * (Z[0] - Z[1]) * u
        t23 = 0.5 * (Z[2] - Z[3]) * u_comp
        b01_0 = i0e(t01)
        b01_1 = i1e(t01)
        b23_0 = i0e(t23)
        b23_1 = i1e(t23)
        base = b01_0 * b23_0
        exp_factor = _np.exp(z01 * u + z23 * u_comp)
        dF = _np.array(
            [
                exp_factor * 0.5 * u * (b01_1 * b23_0 + base),
                exp_factor * 0.5 * u * (-b01_1 * b23_0 + base),
                exp_factor * 0.5 * u_comp * (b01_0 * b23_1 + base),
                exp_factor * 0.5 * u_comp * (-b01_0 * b23_1 + base),
            ]
        )
        return _np.concatenate((_np.array([exp_factor * base]), dF))

    # Here the exponent is linear in u, so the peak is at one endpoint.
    gap = z23 - z01
    points = None
    if _np.abs(gap) > 64:
        width = 32 / _np.abs(gap)
        points = [width if gap > 0 else 1 - width]
    values, _ = quad_vec(integrand_4d, 0, 1, points=points)
    values = 2 * _np.pi**2 * _np.asarray(values, dtype=float)
    return float(values[0]), tuple(float(value) for value in values[1:])


def _calculate_F_cached(Z_key):
    return _calculate_F_and_dF_cached(Z_key)[0]


def _calculate_dF_cached(Z_key):
    return _calculate_F_and_dF_cached(Z_key)[1]


class BinghamDistribution(AbstractHypersphericalDistribution):
    """Bingham distribution on the hypersphere.

    References
    ----------
    Bingham, C. (1974). An antipodally symmetric distribution on the sphere.
    The Annals of Statistics, 2(6), 1201-1225.
    """

    def __init__(self, Z, M):
        Z = array(Z)
        M = array(M)

        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError("M must be square")
        if Z.ndim != 1:
            raise ValueError("Z needs to be a 1-D vector")
        if Z.shape[0] != M.shape[0]:
            raise ValueError("Z has wrong length")
        if not _as_python_bool(all(isfinite(Z))) or not _as_python_bool(
            all(isfinite(M))
        ):
            raise ValueError("Z and M must contain only finite values")
        if not _as_python_bool(abs(Z[-1]) <= 1e-12):
            raise ValueError("Last entry of Z needs to be zero")
        if not _as_python_bool(all(Z[:-1] <= Z[1:])):
            raise ValueError("Values in Z have to be ascending")

        AbstractHypersphericalDistribution.__init__(self, M.shape[0] - 1)

        # Verify that M is orthogonal
        epsilon = array(0.001)
        if not _as_python_bool(max(abs(M @ M.T - eye(self.dim + 1))) < epsilon):
            raise ValueError("M is not orthogonal")

        self.Z = Z
        self.M = M
        self._F = None
        self._dF = None

    @property
    def F(self):
        if self._F is None:
            if self.Z.shape[0] in (2, 3, 4):
                self._F = self.calculate_F(self.Z)
            else:
                # Temporarily set _F to 1 so integrate_numerically can evaluate
                # an unnormalized density for dimensions without a specialized F.
                self._F = 1
                self._F = self.integrate_numerically()
        return self._F

    @F.setter
    def F(self, value):
        self._F = value

    @staticmethod
    def calculate_F(Z):
        """Uses cached special-case formulas for ambient dimensions 2, 3, and 4."""
        return _calculate_F_cached(_cache_key(Z))

    def pdf(self, xs):
        xs = array(xs)
        if xs.ndim == 0 or xs.shape[-1] != self.input_dim:
            raise ValueError(
                f"xs must have trailing dimension {self.input_dim}, got {xs.shape}."
            )

        C = self.M @ diag(self.Z) @ self.M.T
        p = 1 / self.F * exp(sum(xs * (xs @ C), axis=-1))
        return p

    def mean_direction(self):
        raise NotImplementedError(
            "Due to its symmetry, the mean direction is undefined for Bingham distributions."
        )

    def mean_axis(self):
        """
        Returns the principal axis of the Bingham distribution as a unit vector
        in R^{dim+1}. Because of antipodal symmetry, v and -v represent the
        same axis; this method returns one of them.
        """
        # Second-moment / scatter matrix
        S = self.moment()

        # Eigen-decomposition of S (symmetric by construction)
        D, V = linalg.eigh(S)

        # Index of largest eigenvalue
        order = argsort(D)
        axis = V[:, order[-1]]

        # Optionally enforce unit norm (usually already true)
        # axis = axis / linalg.norm(axis)

        return axis

    def multiply(self, B2):
        if not isinstance(B2, BinghamDistribution):
            raise ValueError("B2 must be a BinghamDistribution")
        if self.dim != B2.dim:
            raise ValueError("Dimensions do not match")

        C = (
            self.M @ diag(self.Z.ravel()) @ self.M.T
            + B2.M @ diag(B2.Z.ravel()) @ B2.M.T
        )  # New exponent

        C = 0.5 * (C + C.T)  # Symmetrize
        D, V = linalg.eigh(C)
        order = argsort(D)  # Sort eigenvalues
        V = V[:, order]
        Z_ = D[order]
        Z_ = Z_ - Z_[-1]  # Ensure last entry is zero
        M_ = V
        return BinghamDistribution(Z_, M_)

    def sample(self, n):
        n = _validate_positive_sample_count(n)
        return self.sample_metropolis_hastings(n)

    @property
    def dF(self):
        if self._dF is None:
            self._dF = self.calculate_dF()
        return self._dF

    def calculate_dF(self):
        # Moment reconstruction multiplies these weights by the basis matrix.
        dtype = self.M.dtype if is_floating(self.M) else float
        return array(_calculate_dF_cached(_cache_key(self.Z)), dtype=dtype)

    def sample_kent(self, n):
        raise NotImplementedError("Not yet implemented.")

    def moment(self):
        """
        Returns:
            S (numpy.ndarray): scatter/covariance matrix in R^d
        """
        D = diag(self.dF / self.F)
        # It should already be normalized, but numerical inaccuracies can lead to values unequal to 1
        D = D / sum(diag(D))
        S = self.M @ D @ self.M.T
        S = (S + S.T) / 2  # Enforce symmetry
        return S

    def mode(self):
        """Returns the mode of the Bingham distribution.

        The mode is the eigenvector corresponding to Z=0 (the maximum), i.e.,
        the last column of M.

        Returns:
            mode (numpy.ndarray): mode as a unit vector in R^{dim+1}
        """
        return self.M[:, -1]

    def sample_deterministic(self, _spread=0.5):
        """Returns deterministic sigma-point samples and weights.

        Generates 2*(dim+1) sigma points as ±columns of M with weights
        derived from the normalized moments, so that the weighted scatter
        matrix equals the distribution's moment matrix.

        Parameters:
            _spread (float): spread parameter reserved for future use (e.g., tuning
                the sigma-point placement); currently the samples are always ±M columns

        Returns:
            samples (numpy.ndarray): shape (dim+1, 2*(dim+1)), columns are samples
            weights (numpy.ndarray): shape (2*(dim+1),), non-negative weights summing to 1
        """
        d = self.dF / self.F
        d = d / sum(d)  # normalize
        # ±columns of M with equal weight d_i/2 for both signs
        samples = concatenate([self.M, -self.M], axis=1)
        weights = concatenate([d / 2, d / 2])
        return samples, weights

    @staticmethod
    def _right_mult_matrix(q):
        """Right multiplication matrix for complex (2D) or quaternion (4D).

        For 2D complex q = [a, b]: z * q corresponds to [[a, -b], [b, a]] * z
        For 4D quaternion q = [w, x, y, z]: p * q = R(q) * p where R is returned.
        """
        if q.shape[0] == 2:
            return array([[q[0], -q[1]], [q[1], q[0]]])
        if q.shape[0] == 4:
            w, x, y, z = q[0], q[1], q[2], q[3]
            return array(
                [
                    [w, -x, -y, -z],
                    [x, w, z, -y],
                    [y, -z, w, x],
                    [z, y, -x, w],
                ]
            )
        raise ValueError("Only 2D and 4D are supported")

    def compose(self, B2):
        """Compose two Bingham distributions via complex or quaternion multiplication.

        Computes the Bingham distribution approximating the scatter matrix of
        the product x*y, where x ~ self and y ~ B2 are independent.

        Parameters:
            B2 (BinghamDistribution): second distribution

        Returns:
            BinghamDistribution: composed distribution
        """
        if not isinstance(B2, BinghamDistribution):
            raise ValueError("B2 must be a BinghamDistribution")
        if self.dim != B2.dim:
            raise ValueError("Dimensions must match")
        if self.dim not in (1, 3):
            raise ValueError("Compose only supported for 2D and 4D distributions")

        d2 = B2.dF / B2.F
        d2 = d2 / sum(d2)
        S1 = self.moment()

        n = self.input_dim
        S = zeros((n, n))
        for j in range(n):
            R_j = BinghamDistribution._right_mult_matrix(B2.M[:, j])
            S = S + d2[j] * R_j @ S1 @ R_j.T

        S = (S + S.T) / 2
        return BinghamDistribution.fit_to_moment(S)

    @staticmethod
    def fit_to_moment(S):
        """Fit a Bingham distribution to a given scatter/moment matrix.

        Finds Z and M such that the moment of B(Z, M) matches S.

        Parameters:
            S (numpy.ndarray): symmetric positive semi-definite matrix with trace 1
                (or will be normalized)

        Returns:
            BinghamDistribution: fitted distribution

        Raises:
            ValueError: If the input is not a finite square matrix.
            RuntimeError: If the solver cannot reproduce the target moments.
        """
        if len(S.shape) != 2 or S.shape[0] != S.shape[1]:
            raise ValueError("The scatter matrix must be square.")
        n = S.shape[0]
        _check_moment_dimension(n)
        S_np = _as_numpy_vector(S).reshape(n, n)
        if not _np.all(_np.isfinite(S_np)):
            raise ValueError("The scatter matrix must be finite.")
        # Scale before symmetrizing so even a large unnormalized scatter
        # matrix has a representable trace.
        scale = _np.max(_np.abs(S_np))
        if scale > 0:
            S_np = S_np / scale
        S_np = (S_np + S_np.T) / 2

        # Eigendecompose S: eigenvectors sorted by ascending eigenvalue
        eigenvalues, M_np = _np.linalg.eigh(S_np)
        eigenvalues = eigenvalues.real
        M_np = M_np.real

        # Normalize eigenvalues to get target moments (they should sum to 1)
        eigenvalues = _np.maximum(eigenvalues, 0)
        ev_sum = eigenvalues.sum()
        if ev_sum == 0:
            target_d = _np.ones(n) / n
        else:
            target_d = eigenvalues / ev_sum

        # Repeated eigenvalues must stay paired with the same eigenvectors
        # throughout the solve. Sorting trial parameters here would make the
        # finite-difference Jacobian singular at symmetric solutions.
        def moment_residual(z_free):
            z = _np.append(z_free, 0.0)
            z -= z.max()  # A common offset leaves the moments unchanged.
            derivatives = _np.asarray(_calculate_dF_cached(tuple(z)))
            total = derivatives.sum()
            if not _np.isfinite(total) or total <= 0:
                raise RuntimeError("Bingham moment fit failed to normalize")
            return (derivatives / total - target_d)[:-1]

        if _np.max(_np.abs(target_d - 1.0 / n)) < 1e-14:
            return BinghamDistribution(array(_np.zeros(n)), array(M_np))

        z0 = (target_d[:-1] - target_d[-1]) * 10.0
        z_free, info, status, message = fsolve(
            moment_residual, z0, full_output=True, xtol=1e-11
        )
        # The omitted moment is fixed by the unit trace.
        residual = info["fvec"]
        error = _np.max(_np.abs(_np.append(residual, -residual.sum())))
        # Near uniformity the step-size test can stall at machine precision.
        tolerance = 1e-9 if status == 1 else 1e-14
        if not _np.isfinite(error) or error > tolerance:
            raise RuntimeError(
                f"Bingham moment fit failed (maximum error {error:.3g}). {message}"
            )

        z = _np.append(z_free, 0.0)
        order = _np.argsort(z)
        return BinghamDistribution(array(z[order] - z.max()), array(M_np[:, order]))
