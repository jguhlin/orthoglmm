import numpy as np
import pandas as pd
from hypothesis import given, settings, strategies as st
from statsmodels.stats.multitest import multipletests

from orthoglmm.concat_results import (
    _CHI2_MEDIAN_1DF,
    _finite_numeric_array,
    add_inference_stats,
    lambda_gc,
)
from orthoglmm.statistics import two_sided_p_from_z


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_lambda_gc_permutation_invariant(data):
    n = data.draw(st.integers(min_value=1, max_value=200))
    z = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-6, max_value=6
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    tests = np.array(["A"] * n)
    df = pd.DataFrame({"test": tests, "z": z})
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    df_perm = df.iloc[perm].reset_index(drop=True)

    out1 = lambda_gc(df)
    out2 = lambda_gc(df_perm)
    assert out1.shape == out2.shape
    np.testing.assert_allclose(
        out1["lambda_gc"].to_numpy(), out2["lambda_gc"].to_numpy(), rtol=0, atol=1e-12
    )


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_lambda_gc_matches_known_identity(data):
    n = data.draw(st.integers(min_value=5, max_value=200))
    z = np.linspace(-3, 3, n)
    df = pd.DataFrame({"test": ["A"] * n, "z": z})
    out = lambda_gc(df)
    lam = float(out["lambda_gc"].iloc[0])
    assert np.isfinite(lam)
    assert lam > 0


def test_lambda_gc_ignores_non_numeric_z_values():
    df = pd.DataFrame({"test": ["x", "x", "x"], "z": ["1.0", "bad", "2.0"]})
    out = lambda_gc(df)
    expected = np.median(np.array([1.0, 4.0])) / _CHI2_MEDIAN_1DF

    np.testing.assert_allclose(
        float(out["lambda_gc"].iloc[0]), expected, rtol=0, atol=1e-6
    )


def test_finite_numeric_array_drops_bad_node_z_values():
    values = pd.Series(["1.5", "bad", np.nan, np.inf, "-2.5"])

    np.testing.assert_allclose(
        _finite_numeric_array(values), np.array([1.5, -2.5]), rtol=0, atol=1e-12
    )


def test_add_inference_stats_preserves_existing_pval_column():
    p = np.array([0.01, 0.20, 0.03], dtype=float)
    df = pd.DataFrame({"test": ["A"] * 3, "pval": p, "z": np.zeros(3, dtype=float)})

    out = add_inference_stats(df)

    np.testing.assert_allclose(out["pval"].to_numpy(dtype=float), p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        out["fdr"].to_numpy(dtype=float),
        multipletests(p, method="fdr_bh")[1],
        rtol=0,
        atol=1e-12,
    )


def test_add_inference_stats_marks_out_of_range_p_values_invalid():
    df = pd.DataFrame(
        {
            "test": ["A"] * 5,
            "pval": [-0.1, 0.01, 0.5, 1.2, np.nan],
            "bayes_p": [-0.1, 0.01, 0.5, 1.2, np.nan],
            "p_calibrated_iso": [-0.1, 0.01, 0.5, 1.2, np.nan],
            "rank_two_sided": [-0.1, 0.01, 0.5, 1.2, np.nan],
            "z": np.zeros(5, dtype=float),
        }
    )
    expected = multipletests(np.array([0.01, 0.5], dtype=float), method="fdr_bh")[1]

    out = add_inference_stats(df)

    for col in [
        "fdr",
        "fdr_bayes",
        "iso_fdr_bh",
        "fdr_rank",
        "q_bayes_storey",
        "iso_q_storey",
        "q_rank_storey",
    ]:
        assert np.isnan(out[col].iloc[0])
        assert np.isnan(out[col].iloc[3])
        assert np.isnan(out[col].iloc[4])
    actual_fdr = (
        out[["fdr", "fdr_bayes", "iso_fdr_bh", "fdr_rank"]]
        .iloc[[1, 2]]
        .to_numpy(dtype=float)
    )
    np.testing.assert_allclose(
        actual_fdr, np.tile(expected[:, None], 4), rtol=0, atol=1e-12
    )


def test_add_inference_stats_ci_pvalues_use_survival_tail():
    df = pd.DataFrame(
        {
            "test": ["A"],
            "effect": [10.0],
            "ci_low": [8.04],
            "ci_high": [11.96],
        }
    )

    out = add_inference_stats(df)

    expected = two_sided_p_from_z(out["z"].to_numpy(dtype=float))[0]
    np.testing.assert_allclose(out["pval"].iloc[0], expected, rtol=0, atol=0)
    assert out["pval"].iloc[0] > 0.0


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_add_inference_stats_adds_fdr_columns(data):
    n = data.draw(st.integers(min_value=2, max_value=200))
    p = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    df = pd.DataFrame(
        {
            "test": ["A"] * n,
            "pval": p,
            "bayes_p": p,
            "p_calibrated_iso": p,
            "rank_two_sided": p,
            "z": np.zeros(n, dtype=float),
        }
    )
    out = add_inference_stats(df.copy())
    for col in ["fdr", "fdr_bayes", "iso_fdr_bh", "fdr_rank"]:
        assert col in out.columns
        arr = out[col].to_numpy(dtype=float)
        assert np.all((arr >= 0) | np.isnan(arr))
        assert np.all((arr <= 1) | np.isnan(arr))


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_add_inference_stats_monotone_on_sorted_pvals(data):
    n = data.draw(st.integers(min_value=2, max_value=200))
    p = np.sort(
        np.array(
            data.draw(
                st.lists(
                    st.floats(
                        allow_nan=False,
                        allow_infinity=False,
                        min_value=0.0,
                        max_value=1.0,
                    ),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=float,
        )
    )
    df = pd.DataFrame(
        {
            "test": ["A"] * n,
            "pval": p,
            "bayes_p": p,
            "p_calibrated_iso": p,
            "rank_two_sided": p,
            "z": np.zeros(n, dtype=float),
        }
    )
    out = add_inference_stats(df.copy())
    for col in [
        "fdr",
        "fdr_bayes",
        "iso_fdr_bh",
        "fdr_rank",
        "q_bayes_storey",
        "iso_q_storey",
        "q_rank_storey",
    ]:
        arr = out[col].to_numpy(dtype=float)
        if arr.size > 1:
            finite = arr[np.isfinite(arr)]
            if finite.size > 1:
                assert np.all(np.diff(finite) >= -1e-12)
