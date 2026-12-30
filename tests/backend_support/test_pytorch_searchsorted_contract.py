import importlib.util

import numpy as np
import pytest
from pyrecest._backend.capabilities import (
    get_partial_capabilities,
    get_unsupported_functions,
)
from tests.support.backend_runner import run_backend_code


def test_searchsorted_support_matches_documented_real_input_restriction():
    assert "searchsorted" not in get_unsupported_functions("pytorch")
    assert "searchsorted" in get_partial_capabilities("pytorch")


@pytest.mark.backend_portable
def test_pytorch_searchsorted_accepts_array_like_inputs():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    code = """
import pyrecest.backend as backend
import pyrecest._backend.pytorch as raw_pytorch

assert backend.searchsorted is raw_pytorch.searchsorted
left = raw_pytorch.searchsorted([1.0, 3.0, 5.0], [0.0, 3.0, 4.0])
assert raw_pytorch.to_numpy(left).tolist() == [0, 1, 2]

right = backend.searchsorted([1.0, 3.0, 5.0], [0.0, 3.0, 4.0], side="right")
assert backend.to_numpy(right).tolist() == [0, 2, 2]

out = backend.empty_like(right)
returned = backend.searchsorted([1.0, 3.0, 5.0], [0.0, 3.0, 4.0], out=out)
assert returned is out
assert backend.to_numpy(out).tolist() == [0, 1, 2]

sorter_result = backend.searchsorted([3.0, 1.0, 5.0], [0.0, 3.0, 4.0], sorter=[1, 0, 2])
assert backend.to_numpy(sorter_result).tolist() == [0, 1, 2]
"""
    result = run_backend_code("pytorch", code)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "boundaries, values",
    [
        (np.array([2**24, 2**24 + 1]), np.array([2**24], dtype=np.float32)),
        (np.array([2**24, 2**24 + 2], dtype=np.float32), np.array([2**24 + 1])),
        (np.array([2048, 2049], dtype=np.int16), np.array([2048], dtype=np.float16)),
        (
            np.array([0, 2**63, 2**64 - 1], dtype=np.uint64),
            np.array([1], dtype=np.uint64),
        ),
        (np.array([False, True]), np.array([True])),
        (np.array([]), np.array(np.nan)),
        (np.array([np.nan, np.nan]), np.array([[0.0, np.nan]])),
        (
            np.array([-np.inf, 1.0, 1.0, np.inf, np.nan, np.nan]),
            np.array([-np.inf, 0.0, 1.0, 2.0, np.inf, np.nan]),
        ),
    ],
)
def test_searchsorted_matches_numpy_for_real_tensor_inputs(boundaries, values, side):
    torch = pytest.importorskip("torch")
    from pyrecest._backend import pytorch

    result = pytorch.searchsorted(
        torch.from_numpy(boundaries), torch.from_numpy(values), side=side
    )
    expected = np.searchsorted(boundaries, values, side=side)
    np.testing.assert_array_equal(result.cpu().numpy(), expected)


@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_nan_sorter_and_out(right):
    torch = pytest.importorskip("torch")
    from pyrecest._backend import pytorch

    a = np.array([np.nan, 3.0, np.inf, -np.inf, np.nan, 1.0])
    v = np.array([[0.0, 4.0], [np.inf, np.nan]])
    sorter = np.argsort(a)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = torch.empty(v.shape, device=device, dtype=torch.int32)
    result = pytorch.searchsorted(
        a,
        torch.as_tensor(v, device=device),
        right=right,
        sorter=torch.from_numpy(sorter),
        out=out,
        out_int32=True,
    )
    assert result is out
    expected = np.searchsorted(a, v, side="right" if right else "left", sorter=sorter)
    np.testing.assert_array_equal(result.cpu().numpy(), expected)


def test_searchsorted_rejects_complex_inputs_and_unknown_side():
    pytest.importorskip("torch")
    from pyrecest._backend import pytorch

    with pytest.raises(TypeError, match="real"):
        pytorch.searchsorted([1, 2], [1j])
    with pytest.raises(ValueError, match="side"):
        pytorch.searchsorted([1, 2], [1], side="middle")
