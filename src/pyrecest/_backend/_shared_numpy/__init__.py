from ._dispatch import BACKEND_NAME, _common
from ._dispatch import numpy as _np

_is_iterable = _common._is_iterable
_is_boolean = _common._is_boolean
_get_wider_dtype = _common._get_wider_dtype
array = _common.array
cast = _common.cast
convert_to_wider_dtype = _common.convert_to_wider_dtype
eye = _common.eye
is_array = _common.is_array
get_default_dtype = _common.get_default_dtype
zeros = _common.zeros
_box_unary_scalar = _common._box_unary_scalar
_box_binary_scalar = _common._box_binary_scalar

abs = _box_unary_scalar(target=_np.abs)
arccos = _box_unary_scalar(target=_np.arccos)
arccosh = _box_unary_scalar(target=_np.arccosh)
arcsin = _box_unary_scalar(target=_np.arcsin)
arctanh = _box_unary_scalar(target=_np.arctanh)
ceil = _box_unary_scalar(target=_np.ceil)
cos = _box_unary_scalar(target=_np.cos)
cosh = _box_unary_scalar(target=_np.cosh)
exp = _box_unary_scalar(target=_np.exp)
floor = _box_unary_scalar(target=_np.floor)
log = _box_unary_scalar(target=_np.log)
sign = _box_unary_scalar(target=_np.sign)
sin = _box_unary_scalar(target=_np.sin)
sinh = _box_unary_scalar(target=_np.sinh)
sqrt = _box_unary_scalar(target=_np.sqrt)
tan = _box_unary_scalar(target=_np.tan)
tanh = _box_unary_scalar(target=_np.tanh)

arctan2 = _box_binary_scalar(target=_np.arctan2)
mod = _box_binary_scalar(target=_np.mod)
power = _box_binary_scalar(target=_np.power)


def angle(z, deg=False):
    out = _np.angle(z, deg=deg)
    if isinstance(z, float):
        return cast(out, get_default_dtype())

    return out


def imag(x):
    out = _np.imag(x)
    if is_array(x):
        return out

    return get_default_dtype().type(out)


def real(x):
    out = _np.real(x)
    if is_array(x):
        return out

    return array(out)


def arange(start_or_stop, /, stop=None, step=1, dtype=None, **kwargs):
    if dtype is None and (
        isinstance(stop, float)
        or isinstance(step, float)
        or isinstance(start_or_stop, float)
    ):
        dtype = get_default_dtype()

    if stop is None:
        return _np.arange(start_or_stop, step=step, dtype=dtype)

    return _np.arange(start_or_stop, stop, step=step, dtype=dtype)


def to_numpy(x):
    return x


def from_numpy(x):
    return x


def _normalize_squeeze_axes(axis):
    if isinstance(axis, (int, _np.integer)):
        return (int(axis),)
    return tuple(axis)


def _axis_out_of_bounds_error(axis, ndim):
    axis_error = getattr(getattr(_np, "exceptions", None), "AxisError", None)
    if axis_error is None:
        axis_error = getattr(_np, "AxisError", None)
    if axis_error is None:
        return ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    try:
        return axis_error(axis, ndim=ndim)
    except TypeError:  # pragma: no cover - compatibility with older NumPy APIs
        return axis_error(axis, ndim)


def squeeze(x, axis=None):
    x = _np.asarray(x)
    if axis is None:
        return _np.squeeze(x)

    axes = _normalize_squeeze_axes(axis)
    if not axes:
        return x

    normalized_axes = []
    for one_axis in axes:
        normalized_axis = one_axis + x.ndim if one_axis < 0 else one_axis
        if normalized_axis < 0 or normalized_axis >= x.ndim:
            raise _axis_out_of_bounds_error(one_axis, x.ndim)
        normalized_axes.append(normalized_axis)
    normalized_axes = tuple(normalized_axes)

    if len(set(normalized_axes)) != len(normalized_axes):
        raise ValueError("duplicate value in 'axis'")
    if any(x.shape[one_axis] != 1 for one_axis in normalized_axes):
        return x
    squeeze_axis = normalized_axes[0] if len(normalized_axes) == 1 else normalized_axes
    return _np.squeeze(x, axis=squeeze_axis)


def flatten(x):
    return x.flatten()


def one_hot(labels, num_classes):
    return eye(num_classes, dtype=_np.dtype("uint8"))[labels]


def _is_empty_index_sequence(indices):
    return _is_iterable(indices) and len(indices) == 0


def assignment(x, values, indices, axis=0):
    """Assign values at given indices of an array.

    Parameters
    ----------
    x: array-like, shape=[dim]
        Initial array.
    values: {float, list(float)}
        Value or list of values to be assigned.
    indices: {int, tuple, list(int), list(tuple)}
        Single int or tuple, or list of ints or tuples of indices where value
        is assigned.
        If the length of the tuples is shorter than ndim(x), values are
        assigned to each copy along axis.
    axis: int, optional
        Axis along which values are assigned, if vectorized.

    Returns
    -------
    x_new : array-like, shape=[dim]
        Copy of x with the values assigned at the given indices.

    Notes
    -----
    If a single value is provided, it is assigned at all the indices.
    If a list is given, it must have the same length as indices.
    """
    x_new = copy(array(x))

    if _is_empty_index_sequence(indices):
        return x_new

    use_vectorization = hasattr(indices, "__len__") and len(indices) < ndim(x_new)
    if _is_boolean(indices):
        x_new[indices] = values
        return x_new
    zip_indices = _is_iterable(indices) and _is_iterable(indices[0])
    len_indices = len(indices) if _is_iterable(indices) else 1
    if zip_indices:
        indices = tuple(zip(*indices))
    if not use_vectorization:
        if not zip_indices:
            len_indices = len(indices) if _is_iterable(indices) else 1
        len_values = len(values) if _is_iterable(values) else 1
        if len_values > 1 and len_values != len_indices:
            raise ValueError("Either one value or as many values as indices")
        x_new[indices] = values
    else:
        indices = tuple(list(indices[:axis]) + [slice(None)] + list(indices[axis:]))
        x_new[indices] = values
    return x_new


def assignment_by_sum(x, values, indices, axis=0):
    """Add values at given indices of an array.

    Parameters
    ----------
    x : array-like, shape=[dim]
        Initial array.
    values : {float, list(float)}
        Value or list of values to be assigned.
    indices : {int, tuple, list(int), list(tuple)}
        Single int or tuple, or list of ints or tuples of indices where value
        is assigned.
        If the length of the tuples is shorter than ndim(x), values are
        assigned to each copy along axis.
    axis: int, optional
        Axis along which values are assigned, if vectorized.

    Returns
    -------
    x_new : array-like, shape=[dim]
        Copy of x with the values assigned at the given indices.

    Notes
    -----
    If a single value is provided, it is assigned at all the indices.
    If a list is given, it must have the same length as indices.
    """
    x_new = copy(array(x))

    if _is_empty_index_sequence(indices):
        return x_new

    use_vectorization = hasattr(indices, "__len__") and len(indices) < ndim(x_new)
    if _is_boolean(indices):
        x_new[indices] += values
        return x_new
    zip_indices = _is_iterable(indices) and _is_iterable(indices[0])
    if zip_indices:
        indices = tuple(zip(*indices))
    if not use_vectorization:
        len_indices = len(indices) if _is_iterable(indices) else 1
        len_values = len(values) if _is_iterable(values) else 1
        if len_values > 1 and len_values != len_indices:
            raise ValueError("Either one value or as many values as indices")
        x_new[indices] += values
    else:
        indices = tuple(list(indices[:axis]) + [slice(None)] + list(indices[axis:]))
        x_new[indices] += values
    return x_new


def ndim(x):
    return _np.ndim(x)


def get_slice(x, indices):
    """Return a slice of an array, following Numpy's style.

    Parameters
    ----------
    x : array-like, shape=[dim]
        Initial array.
    indices : iterable(iterable(int))
        Indices which are kept along each axis, starting from 0.

    Returns
    -------
    slice : array-like
        Slice of x given by indices.

    Notes
    -----
    This follows Numpy's convention: indices are grouped by axis.

    Examples
    --------
    >>> a = np.array(range(30)).reshape(3,10)
    >>> get_slice(a, ((0, 2), (8, 9)))
    array([8, 29])
    """
    return x[indices]


def vectorize(x, pyfunc, multiple_args=False, signature=None, **kwargs):
    if multiple_args:
        return _np.vectorize(pyfunc, signature=signature)(*x)
    return _np.vectorize(pyfunc, signature=signature)(x)


def set_diag(x, new_diag):
    """Set the diagonal along the last two axis.

    Parameters
    ----------
    x : array-like, shape=[dim]
        Initial array.
    new_diag : array-like, shape=[dim[-2]]
        Values to set on the diagonal.

    Returns
    -------
    array-like
        The input array, with its diagonal updated in place.

    Notes
    -----
    This mimics tensorflow.linalg.set_diag(x, new_diag), when new_diag is a
    1-D array, but modifies x instead of creating a copy.
    """
    arr_shape = x.shape
    diag_len = min(arr_shape[-2], arr_shape[-1])
    diag_indices = range(diag_len)
    x[..., diag_indices, diag_indices] = new_diag
    return x


def copy(x):
    """Preserve NumPy dtypes and use backend defaults for Python inputs."""
    if isinstance(x, (_np.ndarray, _np.generic)):
        return _np.copy(x)
    return array(x)


def array_from_sparse(indices, data, target_shape):
    """Create an array of given shape, with values at specific indices.

    The rest of the array will be filled with zeros.

    Parameters
    ----------
    indices : iterable(tuple(int))
        Index of each element which will be assigned a specific value.
    data : iterable(scalar)
        Value associated at each index.
    target_shape : tuple(int)
        Shape of the output array.

    Returns
    -------
    a : array, shape=target_shape
        Array of zeros with specified values assigned to specified indices.
    """
    data = array(data)
    out = zeros(target_shape, dtype=data.dtype)
    indices = _np.array(indices)
    if indices.size == 0:
        if data.size != 0:
            raise ValueError("data must be empty when indices are empty")
        return out

    out.put(_np.ravel_multi_index(indices.T, target_shape), data)
    return out


def vec_to_diag(vec):
    """Convert vector to diagonal matrix."""
    d = vec.shape[-1]
    return vec[..., :, None] * eye(d, dtype=vec.dtype)


def tril_to_vec(x, k=0):
    n = x.shape[-1]
    rows, cols = _np.tril_indices(n, k=k)
    return x[..., rows, cols]


def triu_to_vec(x, k=0):
    n = x.shape[-1]
    rows, cols = _np.triu_indices(n, k=k)
    return x[..., rows, cols]


def mat_from_diag_triu_tril(diag, tri_upp, tri_low):
    """Build matrix from given components.

    Forms a matrix from diagonal, strictly upper triangular and
    strictly lower traingular parts.

    Parameters
    ----------
    diag : array_like, shape=[..., n]
    tri_upp : array_like, shape=[..., (n * (n - 1)) / 2]
    tri_low : array_like, shape=[..., (n * (n - 1)) / 2]

    Returns
    -------
    mat : array_like, shape=[..., n, n]
    """
    diag = array(diag)
    tri_upp = array(tri_upp)
    tri_low = array(tri_low)
    diag, tri_upp, tri_low = convert_to_wider_dtype([diag, tri_upp, tri_low])

    n = diag.shape[-1]
    (i,) = _np.diag_indices(n, ndim=1)
    j, k = _np.triu_indices(n, k=1)
    mat = zeros(diag.shape + (n,), dtype=diag.dtype)
    mat[..., i, i] = diag
    mat[..., j, k] = tri_upp
    mat[..., k, j] = tri_low
    return mat


def divide(a, b, ignore_div_zero=False):
    if ignore_div_zero is False:
        return _np.divide(a, b)

    a_arr, b_arr = _np.asarray(a), _np.asarray(b)
    a_arr, b_arr = _np.broadcast_arrays(a_arr, b_arr)
    result_dtype = _np.result_type(a_arr, b_arr)
    if result_dtype.kind in "biu":
        result_dtype = get_default_dtype()
    return _np.divide(
        a_arr,
        b_arr,
        out=zeros(a_arr.shape, dtype=result_dtype),
        where=b_arr != 0,
    )


def ravel_tril_indices(n, k=0, m=None):
    if m is None:
        size = (n, n)
    else:
        size = (n, m)
    idxs = _np.tril_indices(n, k, m)
    return _np.ravel_multi_index(idxs, size)


def matmul(*args, **kwargs):
    converted_args = tuple(arg if is_array(arg) else array(arg) for arg in args)
    return _np.matmul(*converted_args, **kwargs)


def outer(a, b):
    a = a if is_array(a) else array(a)
    b = b if is_array(b) else array(b)

    if a.ndim > 1 and b.ndim > 1:
        return _np.einsum("...i,...j->...ij", a, b)
    if a.ndim == 1 and b.ndim > 1:
        return _np.einsum("i,...j->...ij", a, b)
    if a.ndim > 1 and b.ndim == 1:
        return _np.einsum("...i,j->...ij", a, b)
    return _np.multiply.outer(a, b)


def matvec(A, b):
    A = A if is_array(A) else array(A)
    b = b if is_array(b) else array(b)

    if b.ndim == 1:
        return _np.matmul(A, b)
    if A.ndim == 2:
        return _np.einsum("ij,...j->...i", A, b)
    return _np.einsum("...ij,...j->...i", A, b)


def dot(a, b):
    a = a if is_array(a) else array(a)
    b = b if is_array(b) else array(b)
    if a.ndim == 0 or b.ndim == 0:
        return _np.multiply(a, b)

    if b.ndim == 1:
        return _np.einsum("...i,i->...", a, b)

    if a.ndim == 1:
        return _np.einsum("i,...i->...", a, b)

    return _np.einsum("...i,...i->...", a, b)


def trace(a, offset=0, axis1=-2, axis2=-1, dtype=None, out=None):
    kwargs = {"offset": offset, "axis1": axis1, "axis2": axis2}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if out is not None:
        kwargs["out"] = out
    return _np.trace(a, **kwargs)


def scatter_add(input, dim, index, src):
    """Add values from src into input at the indices specified in index.

    Parameters
    ----------
    input : array-like
        Tensor to scatter values into.
    dim : int
        The axis along which to index.
    index : array-like
        The indices of elements to scatter.
    src : array-like
        The source element(s) to scatter.

    Returns
    -------
    input : array-like
        Modified input array.
    """
    if dim == 0:
        for i, val in zip(index, src):
            input[i] += val
        return input
    if dim == 1:
        for j in range(len(input)):
            for i, val in zip(index[j], src[j]):
                # Preserve the source dtype.  In particular, complex values are
                # valid scatter-add inputs and must not be coerced through float().
                if BACKEND_NAME == "autograd" and hasattr(val, "_value"):
                    val = val._value
                input[j, i] += val
        return input
    raise NotImplementedError
