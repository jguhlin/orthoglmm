import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.qq_plots import _lambda_gc_from_p, _lambda_tail_from_p, _qq_data


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=200,
    )
)
def test_lambda_gc_from_p_permutation_invariant(pvals):
    arr = np.array(pvals, dtype=float)
    rng = np.random.default_rng(0)
    perm = rng.permutation(arr.size)
    lam1 = _lambda_gc_from_p(arr)
    lam2 = _lambda_gc_from_p(arr[perm])
    if lam1 is None or lam2 is None:
        assert lam1 is None and lam2 is None
    else:
        np.testing.assert_allclose(lam1, lam2, rtol=0, atol=1e-12)


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=200,
    )
)
def test_qq_data_monotone_and_shape(pvals):
    arr = np.array(pvals, dtype=float)
    x, y = _qq_data(arr)
    assert x.shape == y.shape
    if x.size > 1:
        assert np.all(np.diff(x) < 0)
        assert np.all(np.diff(y) <= 1e-12)


@settings(max_examples=150, deadline=None)
@given(
    pvals=st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=0, max_value=1),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=200,
    ),
    tail_fraction=st.floats(
        allow_nan=False, allow_infinity=False, min_value=0.001, max_value=0.999
    ),
)
def test_lambda_tail_from_p_permutation_invariant_and_finite(pvals, tail_fraction):
    arr = np.array(pvals, dtype=float)
    rng = np.random.default_rng(1)
    perm = rng.permutation(arr.size)

    lam1 = _lambda_tail_from_p(arr, tail_fraction)
    lam2 = _lambda_tail_from_p(arr[perm], tail_fraction)

    if lam1 is None or lam2 is None:
        assert lam1 is None and lam2 is None
    else:
        assert np.isfinite(lam1)
        assert lam1 >= 0.0
        np.testing.assert_allclose(lam1, lam2, rtol=0, atol=1e-12)


def test_lambda_tail_from_p_rejects_degenerate_tail_fraction():
    assert _lambda_tail_from_p(np.array([0.1, 0.2]), 0.0) is None
    assert _lambda_tail_from_p(np.array([0.1, 0.2]), 1.0) is None
