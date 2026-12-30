"""A selectable backend must also work when other optional stacks are broken."""

from importlib.util import find_spec

import pytest

from tests.support.backend_runner import run_backend_code


@pytest.mark.backend_portable
@pytest.mark.parametrize(
    ("backend", "dependency"),
    [("numpy", None), ("pytorch", "torch"), ("jax", "jax"), ("autograd", "autograd")],
)
def test_backend_import_does_not_touch_unselected_optional_stacks(backend, dependency):
    if dependency and find_spec(dependency) is None:
        pytest.skip(f"{dependency} is not installed")
    result = run_backend_code(
        backend,
        f"""
import sys

unused = {{"torch", "jax", "autograd"}} - {{{dependency!r}}}
attempts = []

class BrokenStack:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in unused:
            attempts.append(fullname)
            raise OSError("broken optional library: " + fullname)

sys.meta_path.insert(0, BrokenStack())
import pyrecest.backend as xp
from pyrecest import format_backend_support_markdown
from pyrecest._backend import _common
from pyrecest.evidence import EvidenceComputationMode

assert xp.__backend_name__ == {backend!r}
assert xp.to_numpy(xp.array([1., 2.])).tolist() == [1., 2.]
assert float(_common.min([2., 1.])) == 1.
assert "BackendFacade" in format_backend_support_markdown()
assert attempts == []
assert unused.isdisjoint(sys.modules)
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.backend_portable
def test_explicit_pytorch_precision_does_not_change_numpy_defaults():
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    result = run_backend_code(
        "numpy",
        """
import numpy as np
import pyrecest.backend as xp
import torch
from pyrecest.backends import get_backend

torch.set_default_dtype(torch.float32)
raw = get_backend("pytorch")
assert raw.get_default_dtype() == torch.float64
assert raw.random.multivariate_normal([0.], [[1.]], size=1).dtype == torch.float64
assert torch.get_default_dtype() == torch.float32

for dtype in (torch.float32, torch.float64):
    raw.set_default_dtype(dtype)
    assert raw.get_default_dtype() == dtype
    assert raw.random.multivariate_normal([0.], [[1.]], size=1).dtype == dtype
    assert xp.get_default_dtype() == np.float64
    assert xp.get_default_cdtype() == np.complex128
    assert xp.eye(2).dtype == xp.ones(2).dtype == np.float64
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.backend_portable
@pytest.mark.parametrize(
    ("backend", "dependency", "check"),
    [
        ("pytorch", "torch", "assert raw.trace([[2., 0.], [0., 3.]]).item() == 5."),
        (
            "jax",
            "jax",
            "assert raw.one_hot([0, 1], depth=2).tolist() == [[1, 0], [0, 1]]",
        ),
        (
            "autograd",
            "autograd",
            "assert raw.random.uniform(3., 1., size=0).shape == (0,)",
        ),
    ],
)
def test_late_raw_import_preserves_contracts_and_selected_facade(
    backend, dependency, check
):
    if find_spec(dependency) is None:
        pytest.skip(f"{dependency} is not installed")
    result = run_backend_code(
        "numpy",
        f"""
import sys
import pyrecest.backend as xp

before = {{k: v for k, v in vars(xp).items() if not k.startswith("_")}}
assert "pyrecest._backend.{backend}" not in sys.modules
import pyrecest._backend.{backend} as raw
{check}
assert xp.__backend_name__ == "numpy"
assert all(getattr(xp, k) is v for k, v in before.items())
assert xp.random.uniform(3., 1., size=0).shape == (0,)
""",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
