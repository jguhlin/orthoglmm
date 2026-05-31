import numpy as np
import pandas as pd
from hypothesis import given, settings, strategies as st

from orthoglmm.concat_results import add_inference_stats


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        min_size=1,
        max_size=200,
    )
)
def test_storey_qvals_bounds_and_shape(pvals):
    df = pd.DataFrame(
        {
            "test": ["group"] * len(pvals),
            "pval": pvals,
            "bayes_p": pvals,
            "p_calibrated_iso": pvals,
            "rank_two_sided": pvals,
            "z": np.zeros(len(pvals), dtype=float),
        }
    )
    out = add_inference_stats(df.copy())
    for col in ["q_bayes_storey", "iso_q_storey", "q_rank_storey"]:
        assert col in out.columns
        arr = out[col].to_numpy(dtype=float)
        assert arr.shape == (len(pvals),)
        assert np.all((arr >= 0) | np.isnan(arr))
        assert np.all((arr <= 1) | np.isnan(arr))


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        min_size=2,
        max_size=200,
    )
)
def test_storey_qvals_permutation_invariance(pvals):
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pvals))
    df1 = pd.DataFrame(
        {
            "test": ["group"] * len(pvals),
            "pval": pvals,
            "bayes_p": pvals,
            "p_calibrated_iso": pvals,
            "rank_two_sided": pvals,
            "z": np.zeros(len(pvals), dtype=float),
        }
    )
    df2 = df1.iloc[perm].reset_index(drop=True)

    out1 = add_inference_stats(df1.copy())
    out2 = add_inference_stats(df2.copy())
    inv = np.argsort(perm)
    np.testing.assert_allclose(
        out1["q_bayes_storey"].to_numpy(),
        out2["q_bayes_storey"].to_numpy()[inv],
        rtol=0,
        atol=1e-12,
    )


@settings(max_examples=120, deadline=None)
@given(
    st.lists(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        min_size=2,
        max_size=200,
    )
)
def test_storey_qvals_monotone_in_sorted_pvals(pvals):
    p_sorted = sorted(pvals)
    df = pd.DataFrame(
        {
            "test": ["group"] * len(p_sorted),
            "pval": p_sorted,
            "bayes_p": p_sorted,
            "p_calibrated_iso": p_sorted,
            "rank_two_sided": p_sorted,
            "z": np.zeros(len(p_sorted), dtype=float),
        }
    )
    out = add_inference_stats(df.copy())
    arr = out["q_bayes_storey"].to_numpy(dtype=float)
    if arr.size > 1:
        assert np.all(np.diff(arr) >= -1e-12)


def test_storey_qvals_all_ones_returns_ones():
    pvals = np.ones(10, dtype=float)
    df = pd.DataFrame(
        {
            "test": ["group"] * len(pvals),
            "pval": pvals,
            "bayes_p": pvals,
            "p_calibrated_iso": pvals,
            "rank_two_sided": pvals,
            "z": np.zeros(len(pvals), dtype=float),
        }
    )
    out = add_inference_stats(df.copy())
    np.testing.assert_allclose(
        out["q_bayes_storey"].to_numpy(), np.ones_like(pvals), rtol=0, atol=1e-12
    )
