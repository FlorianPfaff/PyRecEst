import importlib
import warnings

import numpy.testing as npt
import pytest

PACKAGE = "py" + "recest"


def _optional_module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        pytest.skip("optional recursive-estimation dependency is not installed")


def test_filter_initializes_uniform_identity_state():
    backend = _optional_module(PACKAGE + ".backend")
    if backend.__backend_name__ in ("jax", "pytorch"):
        pytest.skip("not supported on this backend")

    from pyrecest.distributions import FejerHypertoroidalFourierDistribution
    from pyrecest.filters import FejerIdentityFilter

    filt = FejerIdentityFilter((11,))
    assert isinstance(filt.filter_state, FejerHypertoroidalFourierDistribution)
    assert filt.filter_state.transformation == "identity"

    xs = backend.linspace(0.0, 2.0 * backend.pi, 256, endpoint=False)
    integral = float(filt.filter_state.pdf(xs).sum()) * float(2.0 * backend.pi / 256)
    npt.assert_allclose(integral, 1.0, atol=1e-4)


def test_filter_state_assignment_does_not_alias_caller_state():
    backend = _optional_module(PACKAGE + ".backend")
    if backend.__backend_name__ in ("jax", "pytorch"):
        pytest.skip("not supported on this backend")

    from pyrecest.distributions import FejerHypertoroidalFourierDistribution
    from pyrecest.filters import FejerIdentityFilter

    filt = FejerIdentityFilter((11,))
    assigned = FejerHypertoroidalFourierDistribution(
        filt.filter_state.coeff_mat.copy(), **filt.reduction_options
    )

    filt.filter_state = assigned
    expected_coefficients = filt.filter_state.coeff_mat.copy()
    assert filt.filter_state is not assigned

    assigned.coeff_mat[0] += 1.0
    npt.assert_allclose(filt.filter_state.coeff_mat, expected_coefficients)


@pytest.mark.parametrize(("adaptive", "exponent"), [(True, 0.0), (False, 1.0)])
def test_uniform_fejer_update_normalizes_the_product_without_warnings(
    adaptive, exponent
):
    backend = _optional_module(PACKAGE + ".backend")
    if backend.__backend_name__ in ("jax", "pytorch"):
        pytest.skip("not supported on this backend")

    from pyrecest.distributions import FejerHypertoroidalFourierDistribution
    from pyrecest.filters import FejerIdentityFilter

    filt = FejerIdentityFilter((11,), adaptive_reduction=adaptive)
    prior = filt.filter_state
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        filt.update_identity(prior, backend.array([0.0]))
    npt.assert_allclose(filt.filter_state.coeff_mat, prior.coeff_mat, atol=1e-12)
    assert filt.filter_state.reduction_options == prior.reduction_options
    assert filt.filter_state.last_reduction_exponent == exponent
    with pytest.warns(RuntimeWarning, match="Normalization:notNormalized"):
        FejerHypertoroidalFourierDistribution(prior.coeff_mat * 2.0)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("oversampling_factor", 1.5),
        ("exponent_search_steps", 2.5),
    ],
)
def test_filter_rejects_fractional_integer_controls(keyword, value):
    backend = _optional_module(PACKAGE + ".backend")
    if backend.__backend_name__ in ("jax", "pytorch"):
        pytest.skip("not supported on this backend")

    from pyrecest.filters import FejerIdentityFilter

    with pytest.raises(ValueError, match=keyword):
        FejerIdentityFilter((11,), **{keyword: value})


def test_predict_and_update_identity_1d_are_normalized():
    backend = _optional_module(PACKAGE + ".backend")
    if backend.__backend_name__ in ("jax", "pytorch"):
        pytest.skip("not supported on this backend")
    distributions = _optional_module(PACKAGE + ".distributions")

    from pyrecest.filters import FejerIdentityFilter

    wrapped_normal = distributions.WrappedNormalDistribution
    filt = FejerIdentityFilter((31,))
    with pytest.warns(RuntimeWarning, match="setState:nonFourier"):
        filt.filter_state = wrapped_normal(backend.array(1.0), backend.array(0.4))
    with pytest.warns(RuntimeWarning, match="predict_identity:automaticConversion"):
        filt.predict_identity(wrapped_normal(backend.array(0.0), backend.array(0.2)))
    with pytest.warns(RuntimeWarning, match="update_identity:automaticConversion"):
        filt.update_identity(
            wrapped_normal(backend.array(0.0), backend.array(0.7)), backend.array([1.3])
        )

    xs = backend.linspace(0.0, 2.0 * backend.pi, 256, endpoint=False)
    integral = float(filt.filter_state.pdf(xs).sum()) * float(2.0 * backend.pi / 256)
    npt.assert_allclose(integral, 1.0, atol=1e-4)
