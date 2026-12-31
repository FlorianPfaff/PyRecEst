"""PyTorch sort helpers for backend compatibility."""

from __future__ import annotations

from operator import index as _operator_index

import numpy as _np

from pyrecest.backend_support._argsort_contract import (
    ARGSORT_DEFAULT_AXIS,
    resolve_argsort_axis,
)

_SORT_KIND_MESSAGE = (
    "sort kind must be one of 'quicksort', 'heapsort', 'stable', or 'mergesort'"
)
_SORT_CONFLICT_MESSAGE = "sort() got both 'kind' and 'stable' arguments"
_ARGSORT_CONFLICT_MESSAGE = "argsort() got conflicting 'kind' and 'stable' arguments"


def _normalize_bool_flag(value, name, *, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, _np.bool_)):
        return bool(value)
    raise TypeError(f"{name} must be a boolean")


def normalize_sort_axis(axis, torch_module=None):
    """Return a sort axis while preserving NumPy's flatten-all sentinel."""
    if axis is None:
        return None
    if isinstance(axis, (bool, _np.bool_)) or bool(
        torch_module is not None
        and torch_module.is_tensor(axis)
        and axis.ndim == 0
        and axis.dtype == torch_module.bool
    ):
        raise TypeError("an integer is required for the axis")
    return _operator_index(axis)


def resolve_sort_stability(kind, stable):
    """Return the torch ``stable`` flag implied by NumPy-style options."""
    # NumPy treats ``kind`` and ``stable`` as mutually exclusive sort-mode
    # selectors, even when they would imply the same stable/unstable choice.
    if kind is not None and stable is not None:
        raise ValueError(_SORT_CONFLICT_MESSAGE)
    if kind is None:
        return _normalize_bool_flag(stable, "stable", allow_none=True)
    if kind in {"stable", "mergesort"}:
        return True
    if kind in {"quicksort", "heapsort"}:
        return False
    raise ValueError(_SORT_KIND_MESSAGE)


def sort_axis_none(
    backend_module,
    torch_module,
    values,
    axis=-1,
    kind=None,
    order=None,
    *,
    stable=None,
    descending=False,
):
    """Sort values with NumPy-style ``axis=None`` and keyword support."""
    if order is not None:
        raise ValueError("order is not supported by this backend")
    descending = _normalize_bool_flag(descending, "descending")
    values = backend_module.array(values)
    axis = normalize_sort_axis(axis, torch_module)
    stable = resolve_sort_stability(kind, stable)
    if axis is None:
        values = torch_module.flatten(values)
        axis = 0
    return torch_module.sort(
        values,
        dim=axis,
        descending=descending,
        stable=stable if stable is not None else False,
    ).values


def patch_argsort_stability_contract() -> None:
    """Adapt PyTorch argsort for NumPy inputs, axes and sorting options."""
    try:
        import pyrecest._backend.pytorch as raw_pytorch  # pylint: disable=import-outside-toplevel
        import pyrecest.backend as backend  # pylint: disable=import-outside-toplevel
        import torch  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError:  # pragma: no cover - PyTorch backend may be unavailable
        return

    original_argsort = getattr(raw_pytorch, "argsort", None)
    if original_argsort is None:
        return
    if getattr(original_argsort, "_pyrecest_argsort_stability_contract", False):
        if getattr(backend, "__backend_name__", None) == "pytorch":
            backend.argsort = original_argsort
        return

    def argsort(
        a,
        axis=ARGSORT_DEFAULT_AXIS,
        kind=None,
        order=None,
        *,
        stable=None,
        dim=None,
        descending=False,
    ):
        if kind is not None and stable is not None:
            raise ValueError(_ARGSORT_CONFLICT_MESSAGE)
        stable = _normalize_bool_flag(stable, "stable", allow_none=True)
        descending = _normalize_bool_flag(descending, "descending")
        axis = resolve_argsort_axis(axis, dim, torch)
        if order is not None:
            raise ValueError("order is not supported by the PyTorch backend")
        stable = resolve_sort_stability(kind, stable)
        values = raw_pytorch.array(a)
        if axis is None:
            values = values.reshape(-1)
            axis = 0
        return torch.argsort(
            values,
            dim=axis,
            descending=descending,
            stable=stable if stable is not None else False,
        )

    argsort.__name__ = getattr(original_argsort, "__name__", "argsort")
    argsort.__doc__ = getattr(original_argsort, "__doc__", None)
    argsort._pyrecest_arraylike_contract = True
    argsort._pyrecest_numpy_contract = True
    argsort._pyrecest_argsort_stability_contract = True
    raw_pytorch.argsort = argsort
    if getattr(backend, "__backend_name__", None) == "pytorch":
        backend.argsort = argsort
