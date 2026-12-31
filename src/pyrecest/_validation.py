"""Scalar and array checks shared by filters and distributions."""

from numbers import Integral

import numpy as np
from pyrecest.backend import array


def _to_python_bool(value) -> bool:
    """Convert scalar backend boolean values to Python ``bool``."""
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        return bool(value.item())
    return bool(value)


def _is_complex_array(value) -> bool:
    """Return whether a NumPy/JAX array or PyTorch tensor has complex dtype."""
    dtype = getattr(value, "dtype", None)
    if getattr(dtype, "kind", None) == "c":
        return True
    is_complex = getattr(value, "is_complex", None)
    return bool(is_complex()) if callable(is_complex) else False


def _as_positive_integer(value, name: str) -> int:
    """Require an integral scalar for tracker parameters, excluding booleans."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        value_array = array(value)
        if value_array.shape != ():
            raise ValueError(f"{name} must be a scalar integer")
        scalar = value_array.item()
    except AttributeError:
        scalar = value
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc

    if isinstance(scalar, bool) or not isinstance(scalar, Integral):
        raise ValueError(f"{name} must be a positive integer")
    integer = int(scalar)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _validate_positive_sample_count(n) -> int:
    """Accept positive, integer-valued sample counts, including whole floats."""
    count_array = np.asarray(n)
    if count_array.ndim != 0:
        raise ValueError("n must be a scalar integer")

    count = count_array.item()
    if isinstance(count, (bool, np.bool_)):
        raise ValueError("n must be an integer, not a boolean")

    try:
        count_int = int(count)
        count_float = float(count)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("n must be an integer") from exc

    if not np.isfinite(count_float) or not count_float.is_integer():
        raise ValueError("n must be a finite integer")
    if count_int <= 0:
        raise ValueError("n must be positive")
    return count_int
