"""Random draws should preserve explicit RNG state and output placement."""

import numpy as np
import pytest


def test_jax_singular_multivariate_normal_uses_only_the_supplied_state():
    pytest.importorskip("jax")
    from pyrecest._backend.jax import random

    original = random.get_state()
    state = random.create_random_state(123)
    next_state, samples = random.multivariate_normal(
        [2.0, -1.0], [[1.0, 0.0], [0.0, 0.0]], size=4, state=state
    )

    np.testing.assert_array_equal(random.get_state(), original)
    assert not np.array_equal(next_state, state)
    np.testing.assert_array_equal(samples[:, 1], np.full(4, -1.0))


def test_pytorch_empty_integer_draw_preserves_generator_and_output():
    torch = pytest.importorskip("torch")
    from pyrecest._backend.pytorch import random

    generator = torch.Generator().manual_seed(123)
    state = generator.get_state()
    out = torch.empty((0, 2), dtype=torch.int32)
    for low, high in ((4, 3), ([4, 5], [3, 5])):
        result = random.randint(
            low, high, size=out.shape, dtype=np.int32, generator=generator, out=out
        )
        assert result is out
        assert torch.equal(generator.get_state(), state)


def test_pytorch_empty_integer_draw_preserves_zero_dimensional_tensor_device():
    torch = pytest.importorskip("torch")
    from pyrecest._backend.pytorch import random

    high = torch.empty((), dtype=torch.int64, device="meta")
    samples = random.randint(high, size=(0,))
    assert samples.shape == (0,)
    assert samples.device == high.device
