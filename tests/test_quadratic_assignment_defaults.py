import importlib.util

import numpy as np
from pyrecest._backend import numpy as numpy_backend

pytorch_backend = None
if importlib.util.find_spec("torch") is not None:
    from pyrecest._backend import pytorch as pytorch_backend

autograd_backend = None
if importlib.util.find_spec("autograd") is not None:
    from pyrecest._backend import autograd as autograd_backend


def _problem_matrices():
    adjacency = np.array(
        [
            [0.0, 2.0, 1.0],
            [2.0, 0.0, 3.0],
            [1.0, 3.0, 0.0],
        ]
    )
    permuted = adjacency[[1, 2, 0]][:, [1, 2, 0]]
    return adjacency, permuted


def test_numpy_quadratic_assignment_accepts_default_options():
    adjacency, permuted = _problem_matrices()

    assignment = numpy_backend.linalg.quadratic_assignment(adjacency, permuted)

    assert sorted(assignment) == [0, 1, 2]


def test_numpy_quadratic_assignment_still_accepts_options_dict():
    adjacency, permuted = _problem_matrices()

    assignment = numpy_backend.linalg.quadratic_assignment(
        adjacency,
        permuted,
        options={"maximize": False},
    )

    assert sorted(assignment) == [0, 1, 2]


def test_randomized_assignment_leaves_global_rng_and_options_untouched():
    adjacency, permuted = _problem_matrices()
    options = {"P0": "randomized"}
    state = np.random.get_state()

    numpy_backend.linalg.quadratic_assignment(adjacency, permuted, options=options)

    np.testing.assert_equal(np.random.get_state(), state)
    assert options == {"P0": "randomized"}


def test_randomized_assignment_uses_supplied_generator_or_seed():
    adjacency, permuted = _problem_matrices()
    rng = np.random.default_rng(42)
    options = {"rng": 42, "P0": "randomized"}

    from_seed = numpy_backend.linalg.quadratic_assignment(adjacency, permuted, options)
    from_rng = numpy_backend.linalg.quadratic_assignment(
        adjacency, permuted, {**options, "rng": rng}
    )

    assert from_seed == from_rng
    assert options["rng"] == 42
    assert rng.bit_generator.state != np.random.default_rng(42).bit_generator.state


def test_pytorch_quadratic_assignment_accepts_default_options():
    if pytorch_backend is None:
        return
    adjacency, permuted = _problem_matrices()

    assignment = pytorch_backend.linalg.quadratic_assignment(
        pytorch_backend.array(adjacency),
        pytorch_backend.array(permuted),
    )

    assert sorted(assignment) == [0, 1, 2]


def test_autograd_quadratic_assignment_accepts_default_options():
    if autograd_backend is None:
        return
    adjacency, permuted = _problem_matrices()

    assignment = autograd_backend.linalg.quadratic_assignment(
        autograd_backend.array(adjacency),
        autograd_backend.array(permuted),
    )

    assert sorted(assignment) == [0, 1, 2]
