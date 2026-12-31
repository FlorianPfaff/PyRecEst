"""Axis handling shared by JAX and PyTorch argsort, and the JAX adapter."""

from __future__ import annotations

from operator import index

import numpy as np

ARGSORT_DEFAULT_AXIS = object()


def _normalize_axis(axis, torch_module):
    if isinstance(axis, (bool, np.bool_)):
        raise TypeError("an integer is required for the axis")
    if torch_module is not None and torch_module.is_tensor(axis):
        if axis.ndim != 0 or axis.dtype == torch_module.bool:
            raise TypeError("an integer is required for the axis")
    try:
        return index(axis)
    except TypeError as exc:
        raise TypeError("an integer is required for the axis") from exc


def resolve_argsort_axis(axis, dim, torch_module=None) -> int | None:
    """Resolve the NumPy axis and PyTorch dim aliases, including flattening."""
    if dim is not None:
        dim = _normalize_axis(dim, torch_module)
        if axis is not ARGSORT_DEFAULT_AXIS and axis is not None:
            if _normalize_axis(axis, torch_module) != dim:
                raise TypeError("argsort() got both 'axis' and 'dim'")
        return dim
    if axis is ARGSORT_DEFAULT_AXIS:
        return -1
    return None if axis is None else _normalize_axis(axis, torch_module)


def patch_jax_argsort_contract() -> None:
    """Accept array-like inputs and the dim alias in the JAX backend."""
    try:
        import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
        import pyrecest._backend.jax as raw_jax  # pylint: disable=import-outside-toplevel
        import pyrecest.backend as backend  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError:  # pragma: no cover - JAX backend may be unavailable
        return

    original_argsort = getattr(raw_jax, "argsort", None)
    if original_argsort is None:
        return
    if getattr(original_argsort, "_pyrecest_arraylike_contract", False):
        if getattr(backend, "__backend_name__", None) == "jax":
            backend.argsort = original_argsort
        return

    def argsort(
        a,
        axis=ARGSORT_DEFAULT_AXIS,
        kind=None,
        order=None,
        *,
        stable=True,
        descending=False,
        dim=None,
    ):
        axis_value = resolve_argsort_axis(axis, dim)
        return jnp.argsort(
            jnp.asarray(a),
            axis=axis_value,
            kind=kind,
            order=order,
            stable=stable,
            descending=descending,
        )

    argsort.__name__ = getattr(original_argsort, "__name__", "argsort")
    argsort.__doc__ = getattr(original_argsort, "__doc__", None)
    argsort._pyrecest_arraylike_contract = True
    argsort._pyrecest_numpy_contract = True
    raw_jax.argsort = argsort
    if getattr(backend, "__backend_name__", None) == "jax":
        backend.argsort = argsort
