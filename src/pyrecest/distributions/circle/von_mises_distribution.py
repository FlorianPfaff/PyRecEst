# pylint: disable=redefined-builtin,no-name-in-module,no-member
import copy
import math
from numbers import Integral
from operator import index as _operator_index

import numpy as np
from pyrecest.backend import (
    __backend_name__,
    abs,
    arctan2,
    array,
    cos,
    exp,
    imag,
    is_array,
    log,
    maximum,
    mod,
    pi,
    real,
    sin,
    sqrt,
    to_numpy,
    where,
    zeros_like,
)
from scipy.optimize import brentq
from scipy.special import iv, ive
from scipy.stats import vonmises

from .abstract_circular_distribution import AbstractCircularDistribution


def _bessel_i(order, kappa, *, scaled=True):
    """Evaluate SciPy's modified Bessel function without implicit tensor wrapping."""
    function = ive if scaled else iv
    if __backend_name__ == "pytorch" and (is_array(kappa) or is_array(order)):
        tensor = kappa if is_array(kappa) else order
        # Leave Python scalar orders intact so SciPy preserves float32 inputs.
        result = function(
            to_numpy(order) if is_array(order) else order,
            to_numpy(kappa) if is_array(kappa) else kappa,
        )
        return array(result).to(device=tensor.device)
    return function(order, kappa)


def _validate_moment_order(n) -> int:
    """Return a scalar integer trigonometric-moment order."""
    message = "n must be an integer."
    if isinstance(n, (bool, np.bool_)):
        raise ValueError(message)

    ndim = getattr(n, "ndim", None)
    if ndim not in (None, 0):
        raise ValueError(message)

    dtype = getattr(n, "dtype", None)
    if getattr(dtype, "kind", None) == "b" or str(dtype) == "torch.bool":
        raise ValueError(message)

    try:
        order = _operator_index(n)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    return int(order)


class VonMisesDistribution(AbstractCircularDistribution):
    """Von Mises distribution on the circle.

    References
    ----------
    Jammalamadaka, S. R., & SenGupta, A. (2001). Topics in Circular
    Statistics. World Scientific.
    """

    _MOMENT_MAGNITUDE_TOL = 1e-12

    def __init__(
        self,
        mu,
        kappa,
        norm_const: float | None = None,
    ):
        mu, _ = self._as_scalar_and_float(mu, "mu")
        kappa, kappa_scalar = self._as_scalar_and_float(kappa, "kappa")
        if kappa_scalar < 0.0:
            raise ValueError("kappa must be nonnegative.")
        if norm_const is not None:
            norm_const, norm_const_scalar = self._as_scalar_and_float(
                norm_const, "norm_const"
            )
            if norm_const_scalar <= 0.0:
                raise ValueError("norm_const must be positive.")
        super().__init__()
        self.mu = mu
        self.kappa = kappa
        self._norm_const = norm_const
        self._norm_const_is_explicit = norm_const is not None

    def get_params(self):
        return self.mu, self.kappa

    @property
    def norm_const(self):
        if self._norm_const is None:
            self._norm_const = 2.0 * pi * _bessel_i(0, self.kappa, scaled=False)
        return self._norm_const

    def pdf(self, xs):
        return exp(self.ln_pdf(xs))

    def ln_pdf(self, xs):
        """Evaluate the log density without exponentiating the tails."""
        xs = array(xs)
        if getattr(self, "_norm_const_is_explicit", False):
            return self.kappa * cos(xs - self.mu) - log(array(self.norm_const))
        return self.kappa * (cos(xs - self.mu) - 1.0) - log(
            array(2.0 * pi * _bessel_i(0, self.kappa))
        )

    def sample(self, n):
        """Draw samples from the von Mises distribution."""
        dtype_kind = getattr(getattr(n, "dtype", None), "kind", None)
        if (
            isinstance(n, (bool, np.bool_, np.datetime64, np.timedelta64))
            or dtype_kind in {"b", "M", "m"}
            or not isinstance(n, Integral)
            or int(n) <= 0
        ):
            raise ValueError("n must be a positive integer.")
        n = int(n)
        return mod(
            array(vonmises.rvs(kappa=float(self.kappa), loc=float(self.mu), size=n)),
            2.0 * pi,
        )

    def set_mean(self, mu):
        """Return a copy with a replaced mean direction.

        Parameters
        ----------
        mu : scalar
            New mean direction.
        """
        mu, _ = self._as_scalar_and_float(mu, "mu")
        new_dist = copy.deepcopy(self)
        new_dist.mu = mu
        return new_dist

    def set_mode(self, mode):
        """Return a copy with a replaced mode direction.

        For a von Mises distribution, the mode and mean direction are both
        represented by ``mu``. Generic manifold APIs represent a one-dimensional
        mode as a singleton vector, so accept that form in addition to the native
        scalar representation.
        """
        mode = array(mode)
        if mode.shape == (1,):
            mode = mode[0]
        return self.set_mean(mode)

    @staticmethod
    def besselratio(nu, kappa):
        return _bessel_i(nu + 1, kappa) / _bessel_i(nu, kappa)

    def cdf(self, xs, starting_point=0):
        """
        Evaluate cumulative distribution function

        Parameters:
        xs : (n)
            points where the cdf should be evaluated
        starting_point : scalar, optional, default: 0
            point where the cdf is zero (starting point can be
            [0, 2pi) on the circle, default is 0)

        Returns:
        val : (n)
            cdf evaluated at columns of xs
        """
        xs = array(xs)
        if xs.ndim > 1:
            raise ValueError("xs must be a scalar or one-dimensional array")
        starting_point = self._as_float_scalar(starting_point, "starting_point")

        r = zeros_like(xs)

        def to_minus_pi_to_pi_range(angle):
            return mod(angle + pi, 2 * pi) - pi

        r = vonmises.cdf(
            to_minus_pi_to_pi_range(xs),
            kappa=self.kappa,
            loc=to_minus_pi_to_pi_range(self.mu),
        ) - vonmises.cdf(
            to_minus_pi_to_pi_range(starting_point),
            kappa=self.kappa,
            loc=to_minus_pi_to_pi_range(self.mu),
        )

        r = where(
            to_minus_pi_to_pi_range(xs) < to_minus_pi_to_pi_range(starting_point),
            1 + r,
            r,
        )
        return r

    @staticmethod
    def _as_scalar_and_float(value, name: str):
        try:
            value_array = array(value)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{name} must be a scalar.") from exc

        normalized_value = value
        if value_array.ndim > 0:
            if value_array.shape != (1,):
                raise ValueError(f"{name} must be a scalar.")
            normalized_value = value_array[0]

        try:
            scalar = float(normalized_value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a scalar.") from exc

        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be finite.")
        return normalized_value, scalar

    @staticmethod
    def _as_float_scalar(value, name: str) -> float:
        _, scalar = VonMisesDistribution._as_scalar_and_float(value, name)
        return scalar

    @staticmethod
    def _besselratio_scalar(nu, kappa: float) -> float:
        if kappa == 0.0:
            return 0.0
        return float(VonMisesDistribution.besselratio(nu, kappa))

    @staticmethod
    def besselratio_inverse(v, x):
        x_scalar = VonMisesDistribution._as_float_scalar(x, "Bessel-ratio target")
        tol = VonMisesDistribution._MOMENT_MAGNITUDE_TOL

        if x_scalar < 0.0:
            if x_scalar >= -tol:
                return array(0.0)
            raise ValueError("Bessel-ratio target must lie in [0, 1).")
        if x_scalar <= tol:
            return array(0.0)
        if x_scalar >= 1.0 - tol:
            raise ValueError(
                "Bessel-ratio target must be strictly smaller than 1 for a finite "
                "von Mises concentration."
            )

        def residual(kappa: float) -> float:
            return VonMisesDistribution._besselratio_scalar(v, kappa) - x_scalar

        upper = 1.0
        while residual(upper) < 0.0:
            upper *= 2.0
            if upper > 1e12:
                raise ValueError(
                    "Bessel-ratio target is too close to 1 for stable finite inversion."
                )

        return array(brentq(residual, 0.0, upper, xtol=1e-14, rtol=1e-14, maxiter=100))

    def multiply(self, vm2: "VonMisesDistribution") -> "VonMisesDistribution":
        C = self.kappa * cos(self.mu) + vm2.kappa * cos(vm2.mu)
        S = self.kappa * sin(self.mu) + vm2.kappa * sin(vm2.mu)
        mu_ = mod(arctan2(S, C), 2 * pi)
        scale = maximum(abs(C), abs(S))
        safe_scale = where(scale > 0.0, scale, 1.0)
        kappa_ = scale * sqrt((C / safe_scale) ** 2 + (S / safe_scale) ** 2)
        return type(self)(mu_, kappa_)

    def convolve(self, vm2: "VonMisesDistribution") -> "VonMisesDistribution":
        mu_ = mod(self.mu + vm2.mu, 2.0 * pi)
        t = VonMisesDistribution.besselratio(
            0, self.kappa
        ) * VonMisesDistribution.besselratio(0, vm2.kappa)
        kappa_ = VonMisesDistribution.besselratio_inverse(0, t)
        return type(self)(mu_, kappa_)

    def entropy(self):
        result = (
            -self.kappa * VonMisesDistribution.besselratio(0, self.kappa)
            + self.kappa
            + log(array(2.0 * pi * _bessel_i(0, self.kappa)))
        )
        return result

    def trigonometric_moment(self, n: int):
        return self.trigonometric_moment_analytic(n)

    def trigonometric_moment_analytic(self, n: int):
        """Compute any integer moment using scaled modified Bessel functions."""
        n = _validate_moment_order(n)
        if n == 0:
            return array(1.0 + 0.0j)
        if self.kappa == 0.0:
            return array(0.0 + 0.0j)
        order = n if n > 0 else -n
        magnitude = _bessel_i(order, self.kappa) / _bessel_i(0, self.kappa)
        return magnitude * exp(1j * n * self.mu)

    @classmethod
    def from_moment(cls, m):
        """
        Obtain a VM distribution from a given first trigonometric moment.

        Parameters:
            m (scalar): First trigonometric moment (complex number).

        Returns:
            vm (VMDistribution): Distribution obtained by moment matching.
        """
        kappa_ = cls.besselratio_inverse(0, abs(m))
        if cls._as_float_scalar(kappa_, "kappa") == 0.0:
            mu_ = array(0.0)
        else:
            mu_ = mod(arctan2(imag(m), real(m)), 2.0 * pi)
        vm = cls(mu_, kappa_)
        return vm

    def __str__(self) -> str:
        return f"VonMisesDistribution: mu = {self.mu}, kappa = {self.kappa}"
