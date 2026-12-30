"""Insertion indices for real PyTorch tensors with NumPy ordering."""

import numpy as np
import torch

from ._common import _as_torch_compatible_numpy_array, _preferred_tensor_device
from ._dtype import _dtype_as_str


def _as_tensor(value, device):
    if torch.is_tensor(value):
        return value.to(device=device)
    # Keep Python floats at NumPy precision even with a float32 torch default.
    values = _as_torch_compatible_numpy_array(np.asarray(value))
    return torch.as_tensor(values, device=device)


def _sorter_indices(sorter, device):
    """Reject lossy index conversions before casting to torch.long."""
    if sorter is None:
        return None
    if not torch.is_tensor(sorter):
        try:
            sorter = np.asarray(sorter)
        except (OverflowError, TypeError, ValueError) as exc:
            raise TypeError("could not parse sorter argument") from exc
    if sorter.ndim != 1:
        raise TypeError("could not parse sorter argument")
    if torch.is_tensor(sorter):
        valid = sorter.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.uint16,
            torch.uint32,
        )
    else:
        valid = sorter.dtype.kind in "iu" and np.can_cast(sorter.dtype, np.intp)
    if not valid:
        raise TypeError("sorter must only contain integers")
    return _as_tensor(sorter, device).long()


def _comparison_tensors(a, v):
    if a.is_complex() or v.is_complex():
        raise TypeError("PyTorch searchsorted expects real inputs")

    dtype = a.dtype
    if a.dtype != v.dtype:
        # torch.promote_types(int64, float32) loses distinctions above 2**24.
        # Use NumPy's dtype rules, without transferring any tensor data to CPU.
        names = [
            "float32" if d == torch.bfloat16 else _dtype_as_str(d)
            for d in (a.dtype, v.dtype)
        ]
        dtype = getattr(torch, np.promote_types(*names).name)
    # torch.searchsorted has no bool or wide unsigned kernels.
    if dtype in (torch.bool, torch.uint16, torch.uint32):
        dtype = torch.int64
    if dtype == torch.uint64:
        # Flipping the sign bit maps unsigned order onto signed order.
        sign_bit = torch.iinfo(torch.int64).min
        return a.long() ^ sign_bit, v.long() ^ sign_bit
    return a.to(dtype=dtype), v.to(dtype=dtype)


def searchsorted(
    a, v, side="left", sorter=None, *, out=None, right=False, out_int32=False
):
    """Find insertion indices, ordering NaNs after all real values including +inf."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    right = side == "right" or bool(right)
    device = _preferred_tensor_device((a, v, sorter, out))
    sorter = _sorter_indices(sorter, device)
    a, v = _comparison_tensors(_as_tensor(a, device), _as_tensor(v, device))

    # PyTorch advances over NaNs even for finite queries. Search with +inf
    # sentinels, then distinguish +inf from NaN at their shared boundary.
    if a.is_floating_point():
        missing = a.isnan()
        a = a.masked_fill(missing, float("inf"))
    indices = torch.searchsorted(
        a, v, right=right, sorter=sorter, out=out, out_int32=out_int32
    )
    if a.is_floating_point():
        first_nan = a.size(-1) - missing.sum(
            dim=-1, keepdim=a.ndim > 1, dtype=indices.dtype
        )
        at_boundary = v.isposinf() if right else v.isnan()
        torch.where(at_boundary, first_nan, indices, out=indices)
    return indices
