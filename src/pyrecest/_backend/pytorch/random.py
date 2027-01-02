"""Torch based random backend."""

from math import prod as _prod
from numbers import Integral as _Integral

import numpy as _np
import torch as _torch
from torch import get_rng_state as get_state  # For PyRecEst
from torch import set_rng_state as set_state  # For PyRecEst
from torch.distributions.multivariate_normal import (
    MultivariateNormal as _MultivariateNormal,
)

from ._dtype import (
    _allow_complex_dtype,
    _modify_func_default_dtype,
    _normalize_torch_dtype,
)
from ._dtype import get_default_dtype as _get_default_dtype

_COMPLEX_TO_FLOAT_DTYPE = {
    _torch.complex64: _torch.float32,
    _torch.complex128: _torch.float64,
}
_BOOLEAN_TYPES = (bool, _np.bool_)
_PROBABILITY_SUM_ERROR = "probabilities do not sum to a positive value"
_UNIFORM_RANGE_ERROR = "high - low range exceeds valid bounds"
_INTEGER_DTYPES = {
    _torch.uint8,
    _torch.int8,
    _torch.int16,
    _torch.int32,
    _torch.int64,
}
_TORCH_DTYPE_BY_NAME = {
    "bool": _torch.bool,
    "uint8": _torch.uint8,
    "int8": _torch.int8,
    "int16": _torch.int16,
    "int32": _torch.int32,
    "int64": _torch.int64,
    "float16": _torch.float16,
    "float32": _torch.float32,
    "float64": _torch.float64,
    "complex64": _torch.complex64,
    "complex128": _torch.complex128,
}


def _size_type_error():
    return TypeError("size must be None, an integer, or a sequence of integers")


def _scalar_integer_dimension(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, _Integral):
        return int(value)
    if isinstance(value, _np.ndarray) and value.ndim == 0:
        if _np.issubdtype(value.dtype, _np.integer) and not _np.issubdtype(
            value.dtype, _np.bool_
        ):
            return int(value.item())
        return None
    if _torch.is_tensor(value) and value.ndim == 0 and value.dtype in _INTEGER_DTYPES:
        return int(value.item())
    return None


def _looks_like_integer_dimension(value):
    return _scalar_integer_dimension(value) is not None


def _is_zero_dimensional_array_like(value):
    return (isinstance(value, _np.ndarray) and value.ndim == 0) or (
        _torch.is_tensor(value) and value.ndim == 0
    )


def _integer_dimension(value):
    value = _scalar_integer_dimension(value)
    if value is None:
        raise _size_type_error()
    if value < 0:
        raise ValueError("size dimensions must be non-negative")
    return value


def _shape_from_size(size):
    if size is None:
        return ()
    if _looks_like_integer_dimension(size):
        return (_integer_dimension(size),)
    if (
        isinstance(size, (str, bytes))
        or _is_zero_dimensional_array_like(size)
        or not hasattr(size, "__iter__")
    ):
        raise _size_type_error()
    return tuple(_integer_dimension(dim) for dim in size)


def _shape_from_rand_args(dims, size):
    """Convert NumPy-style ``rand`` dimensions and ``size=`` to a shape."""
    if dims:
        if size is not None:
            raise TypeError("Specify either positional dimensions or size, not both.")
        size = dims[0] if len(dims) == 1 else dims
    return _shape_from_size(size)


def _choice_size(size):
    if size is None:
        return None, 1
    size = _shape_from_size(size)
    return size, _prod(size) if size else 1


def _contains_boolean_value(value):
    if isinstance(value, _BOOLEAN_TYPES):
        return True
    if _torch.is_tensor(value):
        return value.dtype == _torch.bool
    try:
        values = _np.asarray(value, dtype=object).reshape(-1)
    except (TypeError, ValueError, RuntimeError):
        return False
    return any(
        isinstance(item, _BOOLEAN_TYPES)
        or (_torch.is_tensor(item) and item.ndim == 0 and item.dtype == _torch.bool)
        for item in values
    )


def _choice_bool(value, name):
    if isinstance(value, _BOOLEAN_TYPES):
        return bool(value)
    if _torch.is_tensor(value) and value.ndim == 0 and value.dtype == _torch.bool:
        return bool(value.item())
    if isinstance(value, _np.ndarray) and value.shape == () and value.dtype.kind == "b":
        return bool(value.item())
    raise TypeError(f"{name} must be a boolean")


def _is_real_numeric_dtype(dtype):
    return dtype.is_floating_point or dtype in _INTEGER_DTYPES


def _coerce_probability_tensor(value, name, device):
    """Preserve Python float precision before promoting to the accumulation dtype."""
    if _contains_boolean_value(value):
        raise TypeError(f"{name} must be real numeric, not boolean")
    try:
        if _torch.is_tensor(value):
            values = value.to(device=device)
        else:
            values = _torch.as_tensor(_np.asarray(value), device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{name} must be real numeric") from exc
    if not _is_real_numeric_dtype(values.dtype):
        raise TypeError(f"{name} must be real numeric")
    dtype = _torch.get_default_dtype()
    if values.dtype.is_floating_point:
        dtype = _torch.promote_types(values.dtype, dtype)
    return values.to(dtype=dtype)


def _normalize_probability_tensor(values):
    scale = values.max()
    if (
        bool(_torch.any(values < 0))
        or not bool(_torch.isfinite(scale))
        or bool(scale <= 0)
    ):
        raise ValueError(_PROBABILITY_SUM_ERROR)
    scaled = values / scale
    total = scaled.sum()
    if not bool(_torch.isfinite(total)) or bool(total <= 0):
        raise ValueError(_PROBABILITY_SUM_ERROR)
    return scaled / total


def _validate_choice_probabilities(p, population_size, device):
    p = _coerce_probability_tensor(p, "p", device)
    if p.ndim != 1 or p.shape[0] != population_size:
        raise ValueError("p must be 1-dimensional with one entry per population item")
    return _normalize_probability_tensor(p)


def _is_array_parameter(value):
    return (
        _torch.is_tensor(value)
        or isinstance(value, (list, tuple))
        or (not isinstance(value, (str, bytes)) and hasattr(value, "__array__"))
    )


def _tensor_device(*values):
    for value in values:
        if _torch.is_tensor(value):
            return value.device
    return None


def _randint_array_size(size, low, high):
    try:
        parameter_shape = tuple(_torch.broadcast_shapes(low.shape, high.shape))
    except RuntimeError as exc:
        raise ValueError("low and high could not be broadcast together") from exc
    if size is None:
        return parameter_shape
    sample_shape = _shape_from_size(size)
    try:
        broadcast_shape = tuple(_torch.broadcast_shapes(sample_shape, parameter_shape))
    except RuntimeError as exc:
        raise ValueError("size, low, and high could not be broadcast together") from exc
    if broadcast_shape != sample_shape:
        raise ValueError("size, low, and high could not be broadcast together")
    return sample_shape


def _validate_randint_array_bound(name, bound):
    if (
        bound.dtype == _torch.bool
        or bound.dtype.is_floating_point
        or bound.dtype.is_complex
    ):
        raise TypeError(f"{name} must contain integer values")


def _normalize_random_dtype(dtype, *, default):
    dtype = _normalize_torch_dtype(dtype, default=default)
    if dtype is None or isinstance(dtype, _torch.dtype):
        return dtype
    try:
        return _TORCH_DTYPE_BY_NAME[str(_np.dtype(dtype))]
    except (KeyError, TypeError):
        return dtype


def _normalize_randint_dtype(dtype):
    """Return an integer dtype for randint outputs."""
    dtype = _normalize_random_dtype(dtype, default=_torch.int64)
    if dtype not in _INTEGER_DTYPES:
        raise TypeError("dtype must be an integer dtype")
    return dtype


def _validate_randint_array_dtype_bounds(low, high, dtype):
    """Reject array bounds that cannot be represented by the output dtype."""
    dtype_info = _torch.iinfo(dtype)
    dtype_name = str(dtype).removeprefix("torch.")
    low_int64 = low.to(dtype=_torch.int64)
    high_int64 = high.to(dtype=_torch.int64)

    if bool(_torch.any(low_int64 < dtype_info.min)) or bool(
        _torch.any(low_int64 > dtype_info.max)
    ):
        raise ValueError(f"low is out of bounds for {dtype_name}")

    # The exclusive upper endpoint may be one greater than the largest value
    # representable by the output dtype, as in randint(255, 256, dtype=uint8).
    # For int64, input tensors cannot represent max + 1, so every accepted high
    # value is already within the valid endpoint range.
    if dtype != _torch.int64 and bool(_torch.any(high_int64 > dtype_info.max + 1)):
        raise ValueError(f"high is out of bounds for {dtype_name}")


def _sample_array_randint_exactly(low, high, dtype, generator):
    """Sample array-valued bounds without passing through floating-point values."""

    flat_low = low.reshape(-1).to(dtype=_torch.int64)
    flat_high = high.reshape(-1).to(dtype=_torch.int64)
    flat_result = _torch.empty(flat_low.shape, dtype=dtype, device=low.device)

    bounds = _torch.stack((flat_low, flat_high), dim=1)
    unique_bounds, inverse = _torch.unique(bounds, dim=0, return_inverse=True)
    order = _torch.argsort(inverse)
    counts = _torch.bincount(inverse, minlength=unique_bounds.shape[0]).tolist()

    offset = 0
    for bound_pair, count in zip(unique_bounds, counts):
        positions = order[offset : offset + count]
        flat_result[positions] = _torch.randint(
            int(bound_pair[0].item()),
            int(bound_pair[1].item()),
            (count,),
            dtype=dtype,
            device=low.device,
            generator=generator,
        )
        offset += count

    return flat_result.reshape(low.shape)


def _randint_array(low, high, size, *args, **kwargs):
    if args:
        raise TypeError(
            "array-valued randint bounds do not support additional positional arguments"
        )
    dtype = kwargs.pop("dtype", None)
    device = kwargs.pop("device", None)
    generator = kwargs.pop("generator", None)
    out = kwargs.pop("out", None)
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected keyword argument(s): {unexpected}")

    low = _torch.as_tensor(low, device=device)
    high = _torch.as_tensor(high, device=device)
    _validate_randint_array_bound("low", low)
    _validate_randint_array_bound("high", high)
    sample_shape = _randint_array_size(size, low, high)
    low = _torch.broadcast_to(low, sample_shape)
    high = _torch.broadcast_to(high, sample_shape)
    if 0 in sample_shape:
        # Empty draws validate broadcasting but never inspect interval values.
        result = _torch.empty(sample_shape, dtype=dtype or _torch.int64, device=device)
    else:
        dtype = _normalize_randint_dtype(dtype)
        if bool(_torch.any(high <= low)):
            raise ValueError("high must be greater than low")
        _validate_randint_array_dtype_bounds(low, high, dtype)
        result = _sample_array_randint_exactly(low, high, dtype, generator)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _scalar_randint_bound(value, name):
    if isinstance(value, _BOOLEAN_TYPES):
        raise TypeError(f"{name} must contain integer values")
    # Meta tensors carry shape and device but have no scalar value to extract.
    if _torch.is_tensor(value) and value.is_meta:
        return value
    scalar = _scalar_integer_dimension(value)
    return value if scalar is None else scalar


def randint(low, high=None, size=None, *args, **kwargs):
    """Draw integer samples without rounding large scalar or array bounds."""
    if high is None and low is None:
        raise TypeError("randint() missing required argument 'high'")
    if "dtype" in kwargs:
        kwargs["dtype"] = _normalize_random_dtype(kwargs["dtype"], default=None)
    # Capture tensor placement before converting zero-dimensional bounds to ints.
    device = _tensor_device(low, high)
    if device is not None and kwargs.get("device") is None:
        kwargs["device"] = device
    low = _scalar_randint_bound(low, "high" if high is None else "low")
    if high is not None:
        high = _scalar_randint_bound(high, "high")

    if _is_array_parameter(low) or _is_array_parameter(high):
        if high is None:
            low, high = 0, low
        return _randint_array(low, high, size, *args, **kwargs)

    shape = _shape_from_size(size)
    if not args and 0 in shape:
        # torch.randint rejects empty intervals even for an empty output.
        kwargs.pop("generator", None)
        out = kwargs.pop("out", None)
        dtype = kwargs.pop("dtype", None) or _torch.int64
        result = _torch.empty(shape, dtype=dtype, **kwargs)
        if out is not None:
            out.copy_(result)
            return out
        return result

    if high is None:
        return _torch.randint(low, shape, *args, **kwargs)
    return _torch.randint(low, high, shape, *args, **kwargs)


def _normal_size(size):
    if size is None:
        return None
    return _shape_from_size(size)


def _broadcasted_parameter_shape(*parameters, message):
    try:
        return tuple(
            _torch.broadcast_shapes(*(parameter.shape for parameter in parameters))
        )
    except RuntimeError as exc:
        raise ValueError(message) from exc


def _sample_shape_from_size_and_parameters(size, parameters, message):
    parameter_shape = _broadcasted_parameter_shape(*parameters, message=message)
    if size is None:
        return parameter_shape
    sample_shape = _shape_from_size(size)
    try:
        broadcast_shape = tuple(_torch.broadcast_shapes(sample_shape, parameter_shape))
    except RuntimeError as exc:
        raise ValueError(message) from exc
    if broadcast_shape != sample_shape:
        raise ValueError(message)
    return sample_shape


def _normal_array_size(size, loc, scale):
    return _sample_shape_from_size_and_parameters(
        size,
        (loc, scale),
        "size, loc, and scale could not be broadcast together",
    )


def _validate_normal_parameter(value, name, *, device=None):
    if _contains_boolean_value(value):
        raise TypeError(f"{name} must be real numeric, not boolean")
    try:
        parameter = _torch.as_tensor(value, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{name} must be real numeric") from exc
    if not _is_real_numeric_dtype(parameter.dtype):
        raise TypeError(f"{name} must be real numeric")
    if bool(_torch.any(~_torch.isfinite(parameter))):
        raise ValueError(f"{name} must be finite")
    return parameter


def _validate_normal_scale(scale, *, device=None):
    scale = _validate_normal_parameter(scale, "scale", device=device)
    if bool(_torch.any(scale < 0)):
        raise ValueError("scale must be non-negative")
    return scale


def _normal_array_parameters(loc, scale):
    device = _tensor_device(loc, scale)
    loc = _validate_normal_parameter(loc, "loc", device=device)
    scale = _validate_normal_scale(scale, device=device)
    dtype = _torch.promote_types(
        _torch.result_type(loc, scale),
        _torch.get_default_dtype(),
    )
    return loc.to(dtype=dtype), scale.to(dtype=dtype)


def _integer_population_size(a):
    if isinstance(a, bool):
        return None
    if isinstance(a, _Integral):
        return int(a)
    if isinstance(a, _np.ndarray) and a.ndim == 0:
        if _np.issubdtype(a.dtype, _np.integer) and not _np.issubdtype(
            a.dtype, _np.bool_
        ):
            return int(a.item())
        return None
    if (
        _torch.is_tensor(a)
        and a.ndim == 0
        and a.dtype != _torch.bool
        and not _torch.is_floating_point(a)
        and not _torch.is_complex(a)
    ):
        return int(a.item())
    return None


def _empty_choice_indices(size, device):
    return _torch.empty(size or (0,), dtype=_torch.long, device=device)


def _choice_indices(
    population_size, size, num_samples, replace, p, device, *, shuffle=True
):
    if population_size <= 0:
        if num_samples == 0:
            return _empty_choice_indices(size, device)
        raise ValueError("a must be greater than 0 unless no samples are taken")

    if p is not None:
        if not replace and num_samples > population_size:
            raise ValueError(
                "Cannot take a larger sample than population when 'replace=False'."
            )
        p = _validate_choice_probabilities(p, population_size, device)
        if not replace and num_samples > int(_torch.count_nonzero(p).item()):
            raise ValueError("Fewer non-zero entries in p than size")
        if num_samples == 0:
            return _empty_choice_indices(size, p.device)
        indices = _torch.multinomial(p, num_samples=num_samples, replacement=replace)
        if size is None:
            return indices[0]
        return indices.reshape(size)

    if num_samples == 0:
        return _empty_choice_indices(size, device)

    if replace:
        return _torch.randint(0, population_size, size or (), device=device)

    if num_samples > population_size:
        raise ValueError(
            "Cannot take a larger sample than population when 'replace=False'."
        )
    indices = _torch.randperm(population_size, device=device)[:num_samples]
    if not bool(shuffle):
        indices = _torch.sort(indices).values
    if size is None:
        return indices[0]
    return indices.reshape(size)


def _normalize_axis(axis, ndim):
    if not _looks_like_integer_dimension(axis):
        raise TypeError("axis must be an integer")
    axis = int(axis)
    if axis < -ndim or axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    return axis % ndim


def _take_choice(a, indices, axis):
    axis = _normalize_axis(axis, a.ndim)
    if indices.ndim == 0:
        return a.select(axis, int(indices.item()))
    flattened_indices = indices.reshape(-1)
    selected = _torch.index_select(a, dim=axis, index=flattened_indices)
    return selected.reshape((*a.shape[:axis], *indices.shape, *a.shape[axis + 1 :]))


def choice(a, size=None, replace=True, p=None, axis=0, shuffle=True):
    replace = _choice_bool(replace, "replace")
    shuffle = _choice_bool(shuffle, "shuffle")
    size, num_samples = _choice_size(size)
    population_size = _integer_population_size(a)
    if population_size is not None:
        device = p.device if _torch.is_tensor(p) else None
        return _choice_indices(
            population_size, size, num_samples, replace, p, device, shuffle=shuffle
        )

    if not _torch.is_tensor(a):
        a = _torch.as_tensor(a)
    if a.ndim == 0:
        raise ValueError(
            "a must be a positive integer or an array with at least one dimension"
        )
    axis = _normalize_axis(axis, a.ndim)
    indices = _choice_indices(
        a.shape[axis], size, num_samples, replace, p, a.device, shuffle=shuffle
    )
    return _take_choice(a, indices, axis)


def seed(*args, **kwargs):
    return _torch.manual_seed(*args, **kwargs)


def rand(*dims, size=None, dtype=None):
    dtype = _normalize_random_dtype(dtype, default=None)
    return _torch.rand(_shape_from_rand_args(dims, size), dtype=dtype)


def _multinomial_sample_count(sample_shape):
    return _prod(sample_shape) if sample_shape else 1


def multinomial(n, pvals, size=None):
    if not _looks_like_integer_dimension(n):
        raise TypeError("n must be a non-negative integer")
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")

    sample_shape = _shape_from_size(size)
    device = pvals.device if _torch.is_tensor(pvals) else None
    pvals = _coerce_probability_tensor(pvals, "pvals", device)
    if pvals.ndim != 1:
        raise ValueError("pvals must be 1-dimensional")
    if pvals.numel() == 0:
        raise ValueError("pvals must contain at least one probability")

    pvals = _normalize_probability_tensor(pvals)

    output_shape = (*sample_shape, pvals.shape[0])
    sample_count = _multinomial_sample_count(sample_shape)
    if n == 0 or sample_count == 0:
        return _torch.zeros(output_shape, dtype=_torch.long, device=pvals.device)

    samples = _torch.multinomial(pvals.expand(sample_count, -1), n, replacement=True)
    counts = _torch.nn.functional.one_hot(samples, num_classes=pvals.shape[0]).sum(
        dim=-2
    )
    return counts.reshape(output_shape)


@_allow_complex_dtype
def normal(loc=0.0, scale=1.0, size=None):
    size = _normal_size(size)
    if not (_is_array_parameter(loc) or _is_array_parameter(scale)):
        _validate_normal_parameter(loc, "loc")
        _validate_normal_scale(scale)
        return _torch.normal(mean=loc, std=scale, size=size or ())

    loc, scale = _normal_array_parameters(loc, scale)
    size = _normal_array_size(size, loc, scale)
    dtype = _torch.result_type(loc, scale)
    return _torch.empty(size, dtype=dtype, device=loc.device).normal_() * scale + loc


def _uniform_size(size, low, high):
    return _sample_shape_from_size_and_parameters(
        size,
        (low, high),
        "size, low, and high could not be broadcast together",
    )


def _validate_uniform_bound(bound, name, *, dtype=None, device=None):
    if _contains_boolean_value(bound):
        raise TypeError(f"{name} must be real numeric, not boolean")
    try:
        bound = _torch.as_tensor(bound, dtype=dtype, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{name} must be real numeric") from exc
    if not _is_real_numeric_dtype(bound.dtype):
        raise TypeError(f"{name} must be real numeric")
    if bool(_torch.any(~_torch.isfinite(bound))):
        raise ValueError("uniform bounds must be finite")
    return bound


def _validate_uniform_bounds(low, high):
    if bool(_torch.any(low > high)):
        raise ValueError("Upper bound must be greater than or equal to lower bound")


def uniform(low=0.0, high=1.0, size=None, dtype=None):
    """Draw uniform samples while rejecting non-representable finite ranges."""

    dtype = _normalize_random_dtype(dtype, default=None)
    device = _tensor_device(low, high)
    low = _validate_uniform_bound(low, "low", dtype=dtype, device=device)
    high = _validate_uniform_bound(high, "high", dtype=dtype, device=device)
    size = _uniform_size(size, low, high)
    _validate_uniform_bounds(low, high)

    arithmetic_dtype = dtype or _torch.promote_types(
        _torch.result_type(low, high), _torch.get_default_dtype()
    )
    low = low.to(dtype=arithmetic_dtype)
    high = high.to(dtype=arithmetic_dtype)
    span = high - low
    if bool(_torch.any(~_torch.isfinite(span))):
        raise OverflowError(_UNIFORM_RANGE_ERROR)
    return span * _torch.rand(size, dtype=arithmetic_dtype, device=device) + low


def _floating_distribution_dtype(*values):
    """Promote precision across all tensor-valued distribution parameters."""

    promoted_dtype = None
    for value in values:
        if not _torch.is_tensor(value):
            continue
        value_dtype = value.dtype
        if value_dtype.is_complex:
            value_dtype = _COMPLEX_TO_FLOAT_DTYPE[value_dtype]
        elif not value_dtype.is_floating_point:
            continue
        promoted_dtype = (
            value_dtype
            if promoted_dtype is None
            else _torch.promote_types(promoted_dtype, value_dtype)
        )
    return promoted_dtype or _get_default_dtype()


def _validate_multivariate_normal_check_valid(check_valid):
    if not isinstance(check_valid, str) or check_valid not in {
        "warn",
        "raise",
        "ignore",
    }:
        raise ValueError("check_valid must be one of 'warn', 'raise', or 'ignore'")
    return check_valid


def _validate_multivariate_normal_tol(tol):
    message = "tol must be a finite non-negative scalar"
    try:
        tol_array = _np.asarray(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        tol_array.shape != ()
        or tol_array.dtype.kind in "Mm"
        or _np.issubdtype(tol_array.dtype, _np.bool_)
    ):
        raise ValueError(message)
    scalar = tol_array.item()
    if isinstance(scalar, (bool, _np.bool_, str, bytes, _np.str_, _np.bytes_)):
        raise ValueError(message)
    try:
        tol_value = float(scalar)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not _np.isfinite(tol_value) or tol_value < 0.0:
        raise ValueError(message)
    return tol_value


def _validate_multivariate_normal_parameter(value, name, *, dtype, device):
    if _contains_boolean_value(value):
        raise TypeError(f"{name} must be real numeric, not boolean")
    try:
        parameter = _torch.as_tensor(value, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{name} must be real numeric") from exc
    if not _is_real_numeric_dtype(parameter.dtype):
        raise TypeError(f"{name} must be real numeric")
    if bool(_torch.any(~_torch.isfinite(parameter))):
        raise ValueError(f"{name} must be finite")
    return parameter.to(dtype=dtype)


@_modify_func_default_dtype(copy=False, kw_only=True)
@_allow_complex_dtype
def _sample_multivariate_normal(mean, cov, size):
    return _MultivariateNormal(mean, cov).sample(_shape_from_size(size))


def _singular_multivariate_normal_factor(mean, cov, tol):
    """Return a square-root factor for a valid singular covariance."""
    if mean.ndim != 1 or cov.ndim != 2:
        return None
    if cov.shape != (mean.shape[0], mean.shape[0]) or mean.shape[0] == 0:
        return None
    if not bool(_torch.allclose(cov, cov.T, rtol=0.0, atol=tol)):
        return None

    symmetric_cov = 0.5 * (cov + cov.T)
    try:
        eigenvalues, eigenvectors = _torch.linalg.eigh(symmetric_cov)
    except RuntimeError:
        return None
    if bool(_torch.any(eigenvalues < -tol)):
        return None

    scale = _torch.max(_torch.abs(eigenvalues))
    rank_tolerance = _torch.finfo(cov.dtype).eps * max(mean.shape[0], 1) * scale
    if bool(_torch.all(eigenvalues > rank_tolerance)):
        return None

    return eigenvectors * _torch.sqrt(_torch.clamp(eigenvalues, min=0.0)).unsqueeze(0)


def _sample_singular_multivariate_normal(mean, factor, size):
    """Sample a singular Gaussian through its eigendecomposition factor."""

    sample_shape = _shape_from_size(size)
    standard_normal = _torch.randn(
        (*sample_shape, mean.shape[0]),
        dtype=mean.dtype,
        device=mean.device,
    )
    return mean + _torch.matmul(standard_normal, factor.T)


def multivariate_normal(mean, cov, size=None, *args, **kwargs):
    """Draw samples with NumPy-compatible validation keyword handling."""
    _validate_multivariate_normal_check_valid(kwargs.pop("check_valid", "warn"))
    tol = _validate_multivariate_normal_tol(kwargs.pop("tol", 1e-8))
    device = _tensor_device(mean, cov)
    dtype = _floating_distribution_dtype(mean, cov)
    mean = _validate_multivariate_normal_parameter(
        mean, "mean", dtype=dtype, device=device
    )
    cov = _validate_multivariate_normal_parameter(
        cov, "cov", dtype=mean.dtype, device=mean.device
    )
    try:
        return _sample_multivariate_normal(mean, cov, size, *args, **kwargs)
    except ValueError:
        if args or kwargs:
            raise
        factor = _singular_multivariate_normal_factor(mean, cov, tol)
        if factor is None:
            raise
        return _sample_singular_multivariate_normal(mean, factor, size)
