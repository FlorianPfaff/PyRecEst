"""Install backend compatibility wrappers only for a requested implementation.

The order matters: public and raw wrappers build on earlier adapters. Keep the
installation explicit here so importing metadata and evidence helpers does not
initialize an unrelated numerical library.
"""

from __future__ import annotations

from pyrecest import _patch_jax_facade, _patch_pytorch_facade, backend
from pyrecest import _backend_runtime_patches as runtime
from pyrecest._backend import capabilities
from pyrecest._backend_submodules import _adapt_pytorch_contracts
from pyrecest.backend_support import _install_jax_support, _install_pytorch_support
from pyrecest.backend_support import _pytorch_trapezoid_numpy_contract as triangular
from pyrecest.backend_support import _random_uniform_empty_contract as uniform
from pyrecest.backend_support._jax_array_from_sparse_contract import (
    patch_jax_array_from_sparse_flat_index_contract,
)
from pyrecest.backend_support._jax_random_empty_contract import (
    patch_jax_randint_empty_size_contract,
)
from pyrecest.backend_support._pytorch_copy_export_contract import (
    patch_pytorch_copy_export_contract,
)
from pyrecest.backend_support._pytorch_nonzero_scalar_contract import (
    patch_pytorch_nonzero_scalar_contract,
)
from pyrecest.backend_support._pytorch_one_hot_scalar_contract import (
    patch_pytorch_one_hot_scalar_contract,
)
from pyrecest.backend_support._pytorch_quantile_empty_batch_contract import (
    patch_pytorch_quantile_empty_batch_contract,
)
from pyrecest.backend_support._pytorch_reduction_axis_contract import (
    patch_pytorch_reduction_axis_contract,
)
from pyrecest.backend_support._pytorch_sort_numpy_contract import (
    patch_argsort_stability_contract,
)
from pyrecest.backend_support._shared_numpy_squeeze_contract import (
    patch_shared_numpy_squeeze_numpy_contract,
)
from pyrecest.backend_tools import _install_pytorch_tools
from pyrecest.stability import (
    _install_jax_helpers,
    _install_pytorch_helpers,
    _patch_shared_numpy_matrix_helpers_arraylike_contract,
)


def _install_pytorch_contracts() -> None:
    _adapt_pytorch_contracts(backend)
    _patch_pytorch_facade()
    patch_pytorch_copy_export_contract()
    uniform._patch_pytorch_uniform_empty_bounds_contract()
    capabilities._patch_pytorch_argsort_contracts()
    capabilities._patch_pytorch_dot_outer_device_contract()
    _install_pytorch_support()
    _install_pytorch_tools()

    runtime.patch_pytorch_array_from_sparse_assignment_contract()
    runtime.patch_pytorch_assignment_uint8_index_contract()
    runtime.patch_pytorch_take_axis_contract()
    runtime.patch_pytorch_close_equal_nan_device_contract()
    runtime.patch_pytorch_repeat_numpy_contract()
    runtime.patch_pytorch_edge_pad_contract()
    runtime.patch_raw_pytorch_reduction_alias_contract()
    runtime.patch_pytorch_transpose_boolean_axes_contract()
    patch_pytorch_nonzero_scalar_contract()
    patch_pytorch_one_hot_scalar_contract()
    patch_pytorch_quantile_empty_batch_contract()
    patch_pytorch_reduction_axis_contract()

    patch_argsort_stability_contract()
    triangular._patch_pytorch_triangular_indices_numpy_contract()
    triangular._patch_rectangular_pytorch_triangular_vector_contract()
    _install_pytorch_helpers()


def _install_jax_contracts() -> None:
    _patch_jax_facade()
    patch_jax_randint_empty_size_contract()
    uniform._patch_jax_uniform_empty_bounds_contract()
    capabilities._patch_jax_argsort_contracts()
    _install_jax_support()
    runtime.patch_jax_take_arraylike_contract()
    patch_jax_array_from_sparse_flat_index_contract()
    triangular._patch_rectangular_jax_triangular_vector_contract()
    _install_jax_helpers()


def install_backend_contracts(name: str) -> None:
    """Configure the selected backend or an explicitly imported raw backend."""
    if name == "pytorch":
        _install_pytorch_contracts()
    elif name == "jax":
        _install_jax_contracts()
    elif name in {"numpy", "autograd"}:
        uniform._patch_shared_numpy_uniform_empty_bounds_contract()
        patch_shared_numpy_squeeze_numpy_contract()
        _patch_shared_numpy_matrix_helpers_arraylike_contract()
