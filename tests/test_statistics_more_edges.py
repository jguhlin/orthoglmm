import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.statistics import rank_inverse_normal


@settings(max_examples=120, deadline=None)
@given(
    st.integers(min_value=1, max_value=200),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10),
)
def test_rank_inverse_normal_all_equal_same_output(n, value):
    arr = np.full(n, value, dtype=float)
    out = rank_inverse_normal(arr)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, out[0])


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_rank_inverse_normal_ties_group_equal(data):
    n = data.draw(st.integers(min_value=2, max_value=200))
    base = data.draw(
        st.lists(st.integers(min_value=-5, max_value=5), min_size=n, max_size=n)
    )
    arr = np.array(base, dtype=float)
    out = rank_inverse_normal(arr)
    for val in np.unique(arr):
        idx = np.where(arr == val)[0]
        if idx.size > 1:
            assert np.allclose(out[idx], out[idx[0]])
