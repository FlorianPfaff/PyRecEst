"""Protect the distinct input conventions of shared validation helpers."""

import numpy as np
import pytest
from pyrecest._validation import (
    _as_positive_integer,
    _is_complex_array,
    _to_python_bool,
    _validate_positive_sample_count,
)
from pyrecest.backend import array


def test_tracker_counts_require_integers_but_sampling_accepts_whole_floats():
    assert _as_positive_integer(array(3), "steps") == 3
    with pytest.raises(ValueError, match="steps"):
        _as_positive_integer(3.0, "steps")
    assert _validate_positive_sample_count(3.0) == 3
    assert _validate_positive_sample_count(np.int64(3)) == 3


@pytest.mark.parametrize("value", [True, np.bool_(True), 0, -1, 1.5, [3]])
def test_invalid_counts(value):
    with pytest.raises(ValueError, match="steps"):
        _as_positive_integer(value, "steps")
    with pytest.raises(ValueError, match="n must"):
        _validate_positive_sample_count(value)


def test_backend_boolean_and_complex_dtypes():
    assert _to_python_bool(array(True)) is True
    assert _to_python_bool(array(False)) is False
    assert _is_complex_array(array([1.0 + 0j]))
    assert not _is_complex_array(array([1.0]))
