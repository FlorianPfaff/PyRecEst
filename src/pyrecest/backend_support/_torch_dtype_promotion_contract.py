"""PyTorch backend compatibility helpers."""

from __future__ import annotations

from operator import index as _operator_index


def patch_pytorch_dtype_promotion_contract() -> None:
    """Make PyTorch backend helpers use PyRecEst compatibility contracts."""
    try:
        import numpy as np  # pylint: disable=import-outside-toplevel
        import pyrecest._backend.pytorch as raw_pytorch  # pylint: disable=import-outside-toplevel
        import pyrecest.backend as backend  # pylint: disable=import-outside-toplevel
        import torch  # pylint: disable=import-outside-toplevel
    except (
        ModuleNotFoundError
    ):  # pragma: no cover - PyTorch backend import failed earlier
        return

    _patch_pytorch_repeat_numpy_contract(raw_pytorch, backend, torch, np)
    _patch_pytorch_diff_numpy_contract(raw_pytorch, backend, torch)
    _patch_pytorch_roll_numpy_contract(raw_pytorch, backend, torch, np)
    _patch_pytorch_transpose_numpy_axes_contract(raw_pytorch, backend, np)
    _patch_pytorch_pad_constant_values_contract(raw_pytorch, backend, torch, np)
    _patch_pytorch_convert_to_wider_dtype(raw_pytorch, backend, torch)
    _patch_pytorch_assignment_numpy_index_contract(raw_pytorch, backend, torch, np)
    _patch_pytorch_logical_device_contract(raw_pytorch, backend, torch)
    _patch_pytorch_comparison_device_contract(raw_pytorch, backend, torch)
    _patch_pytorch_binary_device_contract(raw_pytorch, backend, torch)
    _patch_pytorch_linspace_integer_dtype_contract(raw_pytorch, backend, torch)
    _patch_pytorch_arraylike_helper_contract(raw_pytorch, backend, torch)
    _patch_pytorch_concatenate_axis_none_contract(raw_pytorch, backend, torch)


def _patch_pytorch_convert_to_wider_dtype(raw_pytorch, backend, torch):
    original_convert = raw_pytorch.convert_to_wider_dtype
    if getattr(original_convert, "_pyrecest_torch_promotion_contract", False):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            backend.convert_to_wider_dtype = original_convert
        return

    def convert_to_wider_dtype(tensor_list):
        tensors = list(tensor_list)
        if not tensors:
            return tensors

        promoted_dtype = tensors[0].dtype
        for tensor in tensors[1:]:
            promoted_dtype = torch.promote_types(promoted_dtype, tensor.dtype)

        if all(tensor.dtype == promoted_dtype for tensor in tensors):
            return tensors
        return [raw_pytorch.cast(tensor, dtype=promoted_dtype) for tensor in tensors]

    convert_to_wider_dtype.__name__ = getattr(
        original_convert, "__name__", "convert_to_wider_dtype"
    )
    convert_to_wider_dtype.__doc__ = getattr(original_convert, "__doc__", None)
    convert_to_wider_dtype._pyrecest_torch_promotion_contract = True
    raw_pytorch.convert_to_wider_dtype = convert_to_wider_dtype
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.convert_to_wider_dtype = convert_to_wider_dtype


def _pytorch_repeat_count(repetition) -> int:
    """Return one NumPy-style repeat count as a non-negative integer."""
    try:
        count = _operator_index(repetition)
    except TypeError as exc:
        raise TypeError("repeat counts must be integers") from exc
    if count < 0:
        raise ValueError("repeats may not contain negative values")
    return count


def _pytorch_repeat_counts(repeats, *, numpy_module, torch_module, device):
    """Normalize NumPy-style repeat counts for ``torch.repeat_interleave``."""
    if torch_module.is_tensor(repeats):
        if repeats.ndim > 1:
            raise ValueError("object too deep for desired array")
        if repeats.dtype.is_floating_point or repeats.dtype.is_complex:
            raise TypeError("repeat counts must be integers")
        repeat_counts = repeats.to(device=device, dtype=torch_module.long)
        if bool(torch_module.any(repeat_counts < 0)):
            raise ValueError("repeats may not contain negative values")
        return repeat_counts

    repeats_array = numpy_module.asarray(repeats)
    if repeats_array.shape == ():
        return _pytorch_repeat_count(repeats_array.item())
    if repeats_array.ndim > 1:
        raise ValueError("object too deep for desired array")
    if not numpy_module.can_cast(
        repeats_array.dtype,
        numpy_module.dtype("intp"),
        casting="safe",
    ):
        raise TypeError("repeat counts must be integers")
    repeat_counts = torch_module.as_tensor(
        repeats_array,
        dtype=torch_module.long,
        device=device,
    )
    if bool(torch_module.any(repeat_counts < 0)):
        raise ValueError("repeats may not contain negative values")
    return repeat_counts


def _patch_pytorch_repeat_numpy_contract(raw_pytorch, backend, torch, np) -> None:
    """Make raw/public PyTorch repeat follow the PyRecEst NumPy-style contract."""
    original_repeat = raw_pytorch.repeat
    if getattr(original_repeat, "_pyrecest_numpy_contract", False):
        return

    def repeat(a, repeats, axis=None, *, dim=None, output_size=None):
        if dim is not None:
            if axis is not None and axis != dim:
                raise TypeError("repeat() got both 'axis' and 'dim'")
            axis = dim
        if axis is not None:
            axis = _operator_index(axis)

        values = raw_pytorch.array(a)
        repeat_counts = _pytorch_repeat_counts(
            repeats,
            numpy_module=np,
            torch_module=torch,
            device=values.device,
        )
        kwargs = {"dim": axis}
        if output_size is not None:
            kwargs["output_size"] = output_size
        return original_repeat(values, repeat_counts, **kwargs)

    repeat.__name__ = getattr(original_repeat, "__name__", "repeat")
    repeat.__doc__ = getattr(original_repeat, "__doc__", None)
    repeat._pyrecest_numpy_contract = True
    raw_pytorch.repeat = repeat
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.repeat = repeat


def _patch_pytorch_diff_numpy_contract(raw_pytorch, backend, torch) -> None:
    """Make raw/public PyTorch diff follow the PyRecEst NumPy-style contract."""
    original_diff = raw_pytorch.diff
    if getattr(original_diff, "_pyrecest_numpy_contract", False):
        return
    no_boundary = object()

    def _normalize_axis(axis, ndim):
        axis = _operator_index(axis)
        if axis < 0:
            axis += ndim
        if axis < 0 or axis >= ndim:
            raise IndexError(
                f"axis {axis} is out of bounds for array of dimension {ndim}"
            )
        return axis

    def _boundary(value, reference, axis):
        boundary = raw_pytorch.array(value)
        if boundary.device != reference.device:
            boundary = boundary.to(device=reference.device)
        if boundary.ndim == 0:
            boundary_shape = list(reference.shape)
            boundary_shape[axis] = 1
            boundary = torch.broadcast_to(boundary, tuple(boundary_shape))
        return boundary

    def diff(a, n=1, axis=-1, prepend=no_boundary, append=no_boundary):
        values = raw_pytorch.array(a)
        order = _operator_index(n)
        if order < 0:
            raise ValueError(f"order must be non-negative but got {order}")
        if order == 0:
            return values.clone()
        if values.ndim == 0:
            raise ValueError("diff requires input that is at least one dimensional")

        axis = _normalize_axis(axis, values.ndim)
        diff_inputs = []
        if prepend is not no_boundary:
            diff_inputs.append(_boundary(prepend, values, axis))
        diff_inputs.append(values)
        if append is not no_boundary:
            diff_inputs.append(_boundary(append, values, axis))
        if len(diff_inputs) > 1:
            diff_inputs = raw_pytorch.convert_to_wider_dtype(diff_inputs)
            values = torch.cat(diff_inputs, dim=axis)
        return torch.diff(values, n=order, dim=axis)

    diff.__name__ = getattr(original_diff, "__name__", "diff")
    diff.__doc__ = getattr(original_diff, "__doc__", None)
    diff._pyrecest_numpy_contract = True
    raw_pytorch.diff = diff
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.diff = diff


def _pytorch_roll_int_tuple(value, np, torch, name) -> tuple[int, ...]:
    """Return a scalar or 1-D sequence of NumPy-style roll values."""
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value_array = np.asarray(value)
    if value_array.ndim == 0:
        try:
            return (_operator_index(value_array.item()),)
        except TypeError as exc:
            raise TypeError(f"{name} must contain integers") from exc
    if value_array.ndim != 1:
        raise ValueError(f"{name} must be a scalar or 1-D sequence")
    try:
        return tuple(_operator_index(one_value) for one_value in value_array.tolist())
    except TypeError as exc:
        raise TypeError(f"{name} must contain integers") from exc


def _pytorch_roll_axes(axis, ndim: int, np, torch) -> tuple[int, ...]:
    """Normalize NumPy-style roll axes and validate bounds."""
    axes = _pytorch_roll_int_tuple(axis, np, torch, "axis")
    normalized_axes = tuple(
        one_axis + ndim if one_axis < 0 else one_axis for one_axis in axes
    )
    for original_axis, normalized_axis in zip(axes, normalized_axes):
        if normalized_axis < 0 or normalized_axis >= ndim:
            raise IndexError(
                f"axis {original_axis} is out of bounds for array of dimension {ndim}"
            )
    return normalized_axes


def _pytorch_roll_pairs(shift, axis, ndim: int, np, torch):
    """Broadcast NumPy-style roll shifts and axes, accumulating duplicate axes."""
    shifts = _pytorch_roll_int_tuple(shift, np, torch, "shift")
    axes = _pytorch_roll_axes(axis, ndim, np, torch)
    if not shifts or not axes:
        return (), ()

    try:
        broadcast = np.broadcast(shifts, axes)
    except ValueError as exc:
        raise ValueError("shift and axis are not broadcast-compatible") from exc

    shift_by_axis: dict[int, int] = {}
    for one_shift, one_axis in broadcast:
        shift_by_axis[one_axis] = shift_by_axis.get(one_axis, 0) + int(one_shift)
    return tuple(shift_by_axis.values()), tuple(shift_by_axis.keys())


def _patch_pytorch_roll_numpy_contract(raw_pytorch, backend, torch, np) -> None:
    """Make raw/public PyTorch roll accept NumPy-style array-like inputs."""
    active_pytorch_backend = getattr(backend, "__backend_name__", None) == "pytorch"
    original_roll = raw_pytorch.roll
    if getattr(original_roll, "_pyrecest_numpy_contract", False):
        if active_pytorch_backend:
            backend.roll = original_roll
        return

    def roll(a, shift=None, axis=None, *, shifts=None, dims=None):
        if shifts is not None:
            if shift is not None:
                raise TypeError("roll() got both 'shift' and 'shifts'")
            shift = shifts
        if shift is None:
            raise TypeError("roll() missing required argument 'shift'")
        if dims is not None:
            if axis is not None:
                axis_values = _pytorch_roll_int_tuple(axis, np, torch, "axis")
                dims_values = _pytorch_roll_int_tuple(dims, np, torch, "dims")
                if axis_values != dims_values:
                    raise TypeError("roll() got both 'axis' and 'dims'")
            axis = dims

        values = raw_pytorch.array(a)
        if axis is None:
            shift_values = _pytorch_roll_int_tuple(shift, np, torch, "shift")
            if not shift_values:
                return values.clone()
            flattened = values.reshape(-1)
            return torch.roll(flattened, sum(shift_values), 0).reshape(
                tuple(values.shape)
            )

        roll_shifts, roll_axes = _pytorch_roll_pairs(
            shift, axis, values.ndim, np, torch
        )
        if not roll_shifts:
            return values.clone()
        return torch.roll(values, roll_shifts, roll_axes)

    roll.__name__ = getattr(original_roll, "__name__", "roll")
    roll.__doc__ = getattr(original_roll, "__doc__", None)
    roll._pyrecest_numpy_contract = True
    raw_pytorch.roll = roll
    if active_pytorch_backend:
        backend.roll = roll


def _normalize_transpose_axes(axes, np):
    """Return PyTorch ``permute`` axes from NumPy-style transpose axes."""
    axes_array = np.asarray(axes)
    if axes_array.shape == () or axes_array.ndim != 1:
        raise ValueError("axes don't match array")
    return tuple(_operator_index(axis) for axis in axes_array.tolist())


def _patch_pytorch_transpose_numpy_axes_contract(raw_pytorch, backend, np) -> None:
    """Make raw/public PyTorch transpose accept NumPy-style axes arrays."""
    original_transpose = raw_pytorch.transpose
    if getattr(original_transpose, "_pyrecest_numpy_axes_contract", False):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            backend.transpose = original_transpose
        return

    def transpose(x, axes=None):
        values = raw_pytorch.array(x)
        if axes is None:
            return original_transpose(values, axes=None)
        return values.permute(_normalize_transpose_axes(axes, np))

    transpose.__name__ = getattr(original_transpose, "__name__", "transpose")
    transpose.__doc__ = getattr(original_transpose, "__doc__", None)
    transpose._pyrecest_numpy_axes_contract = True
    raw_pytorch.transpose = transpose
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.transpose = transpose


def _normalize_pad_pairs(pad_width, ndim, np):
    """Return NumPy-style per-axis pad-width pairs as Python integers."""
    pad_width_array = np.asarray(pad_width)
    if not np.issubdtype(pad_width_array.dtype, np.signedinteger):
        raise TypeError("pad_width must be of integral type")
    try:
        pad_pairs = np.broadcast_to(pad_width_array, (ndim, 2))
    except ValueError as exc:
        raise ValueError(
            f"pad_width must be broadcastable to shape ({ndim}, 2)"
        ) from exc
    if np.any(pad_pairs < 0):
        raise ValueError("index can't contain negative values")
    return tuple(
        (_operator_index(before), _operator_index(after))
        for before, after in pad_pairs.tolist()
    )


def _normalize_constant_value_pairs(constant_values, ndim, np):
    """Return NumPy-style per-axis constant-value pairs."""
    try:
        constant_pairs = np.broadcast_to(np.asarray(constant_values), (ndim, 2))
    except ValueError as exc:
        raise ValueError(
            f"constant_values must be broadcastable to shape ({ndim}, 2)"
        ) from exc
    return tuple(tuple(pair) for pair in constant_pairs.tolist())


def _filled_pad_block(shape, value, reference, torch):
    """Return a constant-filled block compatible with ``reference``."""
    scalar_value = torch.as_tensor(
        value, dtype=reference.dtype, device=reference.device
    )
    if scalar_value.ndim != 0:
        raise ValueError("constant_values entries must be scalar")
    block = torch.empty(tuple(shape), dtype=reference.dtype, device=reference.device)
    block.fill_(scalar_value)
    return block


def _constant_pad(values, pad_width, constant_values, torch, np):
    """Pad a tensor with NumPy-style per-axis constant values."""
    pad_pairs = _normalize_pad_pairs(pad_width, values.ndim, np)
    constant_pairs = _normalize_constant_value_pairs(constant_values, values.ndim, np)
    result = values
    for axis, ((before, after), (before_value, after_value)) in enumerate(
        zip(pad_pairs, constant_pairs)
    ):
        if before:
            before_shape = list(result.shape)
            before_shape[axis] = before
            before_block = _filled_pad_block(before_shape, before_value, result, torch)
            result = torch.cat((before_block, result), dim=axis)
        if after:
            after_shape = list(result.shape)
            after_shape[axis] = after
            after_block = _filled_pad_block(after_shape, after_value, result, torch)
            result = torch.cat((result, after_block), dim=axis)
    return result


def _patch_pytorch_pad_constant_values_contract(
    raw_pytorch, backend, torch, np
) -> None:
    """Make raw/public PyTorch pad accept NumPy-style constant_values."""
    original_pad = raw_pytorch.pad
    if getattr(original_pad, "_pyrecest_constant_values_contract", False):
        return

    def pad(a, pad_width, mode="constant", constant_values=0.0):
        values = raw_pytorch.array(a)
        if mode != "constant":
            _normalize_pad_pairs(pad_width, values.ndim, np)
            return original_pad(
                values,
                pad_width,
                mode=mode,
                constant_values=constant_values,
            )
        return _constant_pad(values, pad_width, constant_values, torch, np)

    pad.__name__ = getattr(original_pad, "__name__", "pad")
    pad.__doc__ = getattr(original_pad, "__doc__", None)
    pad._pyrecest_constant_values_contract = True
    raw_pytorch.pad = pad
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.pad = pad


def _pytorch_numpy_index_array(index, numpy_module, torch_module):
    """Return tensor indices for NumPy index arrays before helper len() checks."""
    if not isinstance(index, numpy_module.ndarray):
        return index
    if numpy_module.issubdtype(index.dtype, numpy_module.bool_):
        return torch_module.as_tensor(index, dtype=torch_module.bool)
    if numpy_module.issubdtype(index.dtype, numpy_module.integer):
        return torch_module.as_tensor(index, dtype=torch_module.long)
    return index


def _is_pytorch_scalar_coordinate_index(index, torch_module, numpy_module):
    """Return whether ``index`` is an integer scalar coordinate component."""
    if isinstance(index, (bool, numpy_module.bool_)):
        return False

    if torch_module.is_tensor(index):
        if index.ndim != 0:
            return False
        if (
            index.dtype in {torch_module.bool, torch_module.uint8}
            or index.dtype.is_floating_point
            or index.dtype.is_complex
        ):
            return False
        return True

    if isinstance(index, numpy_module.ndarray):
        if index.shape != ():
            return False
        if (
            numpy_module.issubdtype(index.dtype, numpy_module.bool_)
            or numpy_module.issubdtype(index.dtype, numpy_module.floating)
            or numpy_module.issubdtype(index.dtype, numpy_module.complexfloating)
        ):
            return False
        index = index.item()

    try:
        _operator_index(index)
    except TypeError:
        return False
    return True


def _pytorch_scalar_coordinate_index(index, torch_module, numpy_module) -> int:
    """Return a Python int coordinate component."""
    if torch_module.is_tensor(index):
        index = index.item()
    elif isinstance(index, numpy_module.ndarray):
        index = index.item()
    return _operator_index(index)


def _pytorch_singleton_coordinate_sequence(indices, torch_module, numpy_module):
    """Normalize ``[(i, j, ...)]`` to ``(i, j, ...)`` before vectorization checks."""
    if not isinstance(indices, (list, tuple)) or len(indices) != 1:
        return None

    coordinate = indices[0]
    if not isinstance(coordinate, (list, tuple)) or not coordinate:
        return None

    if not all(
        _is_pytorch_scalar_coordinate_index(component, torch_module, numpy_module)
        for component in coordinate
    ):
        return None

    return tuple(
        _pytorch_scalar_coordinate_index(component, torch_module, numpy_module)
        for component in coordinate
    )


def _wrap_assignment_numpy_index_helper(original_helper, torch_module, numpy_module):
    """Normalize NumPy index arrays before assignment helper len() checks."""
    if getattr(original_helper, "_pyrecest_numpy_index_contract", False):
        return original_helper

    def assignment(x, values, indices, axis=0):
        singleton_coordinate = _pytorch_singleton_coordinate_sequence(
            indices,
            torch_module,
            numpy_module,
        )
        if singleton_coordinate is not None:
            indices = singleton_coordinate
        else:
            indices = _pytorch_numpy_index_array(indices, numpy_module, torch_module)
        return original_helper(x, values, indices, axis=axis)

    assignment.__name__ = getattr(original_helper, "__name__", "assignment")
    assignment.__doc__ = getattr(original_helper, "__doc__", None)
    assignment._pyrecest_numpy_index_contract = True
    return assignment


def _patch_pytorch_assignment_numpy_index_contract(
    raw_pytorch, backend, torch, np
) -> None:
    """Make PyTorch assignment helpers accept NumPy integer and boolean indices."""
    helper_names = ("assignment", "assignment_by_sum")
    if all(
        getattr(
            getattr(raw_pytorch, helper_name, None),
            "_pyrecest_numpy_index_contract",
            False,
        )
        for helper_name in helper_names
    ):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            for helper_name in helper_names:
                setattr(backend, helper_name, getattr(raw_pytorch, helper_name))
        return
    for helper_name in helper_names:
        wrapped_helper = _wrap_assignment_numpy_index_helper(
            getattr(raw_pytorch, helper_name),
            torch,
            np,
        )
        setattr(raw_pytorch, helper_name, wrapped_helper)
        if getattr(backend, "__backend_name__", None) == "pytorch":
            setattr(backend, helper_name, wrapped_helper)


def _preferred_pytorch_device(torch_module, *values):
    """Return a non-CPU tensor device when mixed-device operands are present."""
    for value in values:
        if torch_module.is_tensor(value) and value.device.type != "cpu":
            return value.device
    for value in values:
        if torch_module.is_tensor(value):
            return value.device
    return None


def _as_pytorch_tensor_on_device(value, torch_module, *, device, dtype=None):
    """Return ``value`` as a tensor on ``device``."""
    if torch_module.is_tensor(value):
        if device is not None and value.device != device:
            value = value.to(device=device)
        if dtype is not None and value.dtype != dtype:
            value = value.to(dtype=dtype)
        return value
    return torch_module.as_tensor(value, dtype=dtype, device=device)


def _patch_pytorch_logical_device_contract(raw_pytorch, backend, torch) -> None:
    """Keep logical helpers on an existing non-CPU tensor device."""
    helper_names = ("logical_and", "where")
    if all(
        getattr(
            getattr(raw_pytorch, helper_name, None),
            "_pyrecest_device_contract",
            False,
        )
        for helper_name in helper_names
    ):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            for helper_name in helper_names:
                setattr(backend, helper_name, getattr(raw_pytorch, helper_name))
        return
    original_logical_and = raw_pytorch.logical_and
    original_where = raw_pytorch.where

    def logical_and(x, y):
        device = _preferred_pytorch_device(torch, x, y)
        return torch.logical_and(
            _as_pytorch_tensor_on_device(x, torch, device=device),
            _as_pytorch_tensor_on_device(y, torch, device=device),
        )

    def where(condition, x=None, y=None):
        device = _preferred_pytorch_device(torch, condition, x, y)
        condition = _as_pytorch_tensor_on_device(
            condition,
            torch,
            device=device,
            dtype=torch.bool,
        )

        if x is None and y is None:
            return torch.where(condition)
        if x is None or y is None:
            raise ValueError("either both or neither of x and y should be given")

        x = _as_pytorch_tensor_on_device(x, torch, device=device)
        y = _as_pytorch_tensor_on_device(y, torch, device=device)
        result_dtype = torch.result_type(x, y)
        return torch.where(
            condition,
            x.to(dtype=result_dtype),
            y.to(dtype=result_dtype),
        )

    logical_and.__name__ = getattr(original_logical_and, "__name__", "logical_and")
    logical_and.__doc__ = getattr(original_logical_and, "__doc__", None)
    logical_and._pyrecest_device_contract = True
    where.__name__ = getattr(original_where, "__name__", "where")
    where.__doc__ = getattr(original_where, "__doc__", None)
    where._pyrecest_device_contract = True

    raw_pytorch.logical_and = logical_and
    raw_pytorch.where = where
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.logical_and = logical_and
        backend.where = where


def _is_array_like_operand(value):
    if isinstance(value, (str, bytes)):
        return False
    return isinstance(value, (list, tuple)) or hasattr(value, "__array__")


def _binary_operand(value, torch_module, *, box_array_like, device):
    if torch_module.is_tensor(value):
        if device is not None and value.device != device:
            return value.to(device=device)
        return value
    if box_array_like and _is_array_like_operand(value):
        return torch_module.as_tensor(value, device=device)
    return value


def _wrap_binary_device_helper(original_helper, torch_module, *, box_x2):
    def binary_helper(x1, x2, *args, **kwargs):
        device = _preferred_pytorch_device(torch_module, x1, x2)
        x1 = _binary_operand(x1, torch_module, box_array_like=True, device=device)
        x2 = _binary_operand(x2, torch_module, box_array_like=box_x2, device=device)
        return original_helper(x1, x2, *args, **kwargs)

    binary_helper.__name__ = getattr(original_helper, "__name__", "binary_helper")
    binary_helper.__doc__ = getattr(original_helper, "__doc__", None)
    binary_helper._pyrecest_device_contract = True
    return binary_helper


def _wrap_tensor_binary_device_helper(original_helper, torch_module):
    def binary_helper(x1, x2, *args, **kwargs):
        device = _preferred_pytorch_device(torch_module, x1, x2)
        x1 = _as_pytorch_tensor_on_device(x1, torch_module, device=device)
        x2 = _as_pytorch_tensor_on_device(x2, torch_module, device=device)
        return original_helper(x1, x2, *args, **kwargs)

    binary_helper.__name__ = getattr(original_helper, "__name__", "binary_helper")
    binary_helper.__doc__ = getattr(original_helper, "__doc__", None)
    binary_helper._pyrecest_device_contract = True
    return binary_helper


def _patch_pytorch_comparison_device_contract(raw_pytorch, backend, torch) -> None:
    """Make PyTorch comparison helpers accept NumPy-style array-like inputs."""
    helper_names = (
        "greater",
        "less",
        "logical_or",
        "equal",
        "less_equal",
        "array_equal",
    )
    if all(
        getattr(
            getattr(raw_pytorch, helper_name, None), "_pyrecest_device_contract", False
        )
        for helper_name in helper_names
    ):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            for helper_name in helper_names:
                setattr(backend, helper_name, getattr(raw_pytorch, helper_name))
        return
    for helper_name in helper_names:
        wrapped_helper = _wrap_tensor_binary_device_helper(
            getattr(raw_pytorch, helper_name),
            torch,
        )
        setattr(raw_pytorch, helper_name, wrapped_helper)
        if getattr(backend, "__backend_name__", None) == "pytorch":
            setattr(backend, helper_name, wrapped_helper)


def _patch_pytorch_binary_device_contract(raw_pytorch, backend, torch) -> None:
    """Keep boxed PyTorch binary helper operands on an existing non-CPU device."""
    helpers = {
        "arctan2": True,
        "mod": False,
        "power": False,
    }
    if all(
        getattr(
            getattr(raw_pytorch, helper_name, None), "_pyrecest_device_contract", False
        )
        for helper_name in helpers
    ):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            for helper_name in helpers:
                setattr(backend, helper_name, getattr(raw_pytorch, helper_name))
        return

    for helper_name, box_x2 in helpers.items():
        wrapped_helper = _wrap_binary_device_helper(
            getattr(raw_pytorch, helper_name),
            torch,
            box_x2=box_x2,
        )
        setattr(raw_pytorch, helper_name, wrapped_helper)
        if getattr(backend, "__backend_name__", None) == "pytorch":
            setattr(backend, helper_name, wrapped_helper)


def _integer_torch_dtype(dtype, raw_pytorch, torch):
    """Return an explicit integer torch dtype, or ``None`` for non-integers."""
    if dtype is None:
        return None
    try:
        torch_dtype = raw_pytorch.as_dtype(dtype)
    except (KeyError, TypeError, ValueError):
        return None
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    return torch_dtype if torch_dtype in integer_dtypes else None


def _patch_pytorch_linspace_integer_dtype_contract(raw_pytorch, backend, torch) -> None:
    """Make PyTorch linspace match NumPy flooring for explicit integer dtypes."""
    original_linspace = raw_pytorch.linspace
    if getattr(original_linspace, "_pyrecest_integer_dtype_contract", False):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            backend.linspace = original_linspace
        return

    def linspace(start, stop, num=50, endpoint=True, dtype=None):
        integer_dtype = _integer_torch_dtype(dtype, raw_pytorch, torch)
        if integer_dtype is None:
            return original_linspace(
                start,
                stop,
                num=num,
                endpoint=endpoint,
                dtype=dtype,
            )
        values = original_linspace(start, stop, num=num, endpoint=endpoint, dtype=None)
        return torch.floor(values).to(dtype=integer_dtype)

    linspace.__name__ = getattr(original_linspace, "__name__", "linspace")
    linspace.__doc__ = getattr(original_linspace, "__doc__", None)
    linspace._pyrecest_integer_dtype_contract = True
    raw_pytorch.linspace = linspace
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.linspace = linspace


def _arraylike_tensor(value, raw_pytorch, torch):
    """Return array-like helper input as a PyTorch tensor."""
    if torch.is_tensor(value):
        return value
    return raw_pytorch.array(value)


def _wrap_arraylike_unary_helper(original_helper, raw_pytorch, torch):
    """Normalize NumPy-style array-like inputs before tensor-only helpers."""
    if getattr(original_helper, "_pyrecest_arraylike_contract", False):
        return original_helper

    def unary_helper(input, *args, **kwargs):  # pylint: disable=redefined-builtin
        return original_helper(
            _arraylike_tensor(input, raw_pytorch, torch),
            *args,
            **kwargs,
        )

    unary_helper.__name__ = getattr(original_helper, "__name__", "unary_helper")
    unary_helper.__doc__ = getattr(original_helper, "__doc__", None)
    unary_helper._pyrecest_arraylike_contract = True
    return unary_helper


def _patch_pytorch_arraylike_helper_contract(raw_pytorch, backend, torch) -> None:
    """Make tensor-like PyTorch helpers accept NumPy-style array-like inputs."""
    helper_names = ("isfinite", "isinf", "isnan", "isreal")
    if all(
        getattr(
            getattr(raw_pytorch, helper_name, None),
            "_pyrecest_arraylike_contract",
            False,
        )
        for helper_name in helper_names
    ):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            for helper_name in helper_names:
                setattr(backend, helper_name, getattr(raw_pytorch, helper_name))
        return

    for helper_name in helper_names:
        wrapped_helper = _wrap_arraylike_unary_helper(
            getattr(raw_pytorch, helper_name),
            raw_pytorch,
            torch,
        )
        setattr(raw_pytorch, helper_name, wrapped_helper)
        if getattr(backend, "__backend_name__", None) == "pytorch":
            setattr(backend, helper_name, wrapped_helper)


def _patch_pytorch_concatenate_axis_none_contract(raw_pytorch, backend, torch) -> None:
    """Make PyTorch concatenate flatten inputs when axis is ``None``."""
    original_concatenate = raw_pytorch.concatenate
    if getattr(original_concatenate, "_pyrecest_axis_none_contract", False):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            backend.concatenate = original_concatenate
        return

    def concatenate(seq, axis=0, out=None):
        tensors = [raw_pytorch.array(item) for item in seq]
        if axis is None:
            tensors = [tensor.reshape(-1) for tensor in tensors]
            axis_arg = 0
        else:
            axis_arg = _operator_index(axis)
        tensors = raw_pytorch.convert_to_wider_dtype(tensors)
        return torch.cat(tensors, dim=axis_arg, out=out)

    concatenate.__name__ = getattr(original_concatenate, "__name__", "concatenate")
    concatenate.__doc__ = getattr(original_concatenate, "__doc__", None)
    concatenate._pyrecest_axis_none_contract = True
    raw_pytorch.concatenate = concatenate
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.concatenate = concatenate


__all__ = ["patch_pytorch_dtype_promotion_contract"]
