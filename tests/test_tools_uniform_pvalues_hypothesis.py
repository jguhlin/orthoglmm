import numpy as np
from hypothesis import given, settings, strategies as st

import pandas as pd

from orthoglmm.tools import (
    _evaluate_null_columns,
    _format_uniform_summary,
    _summarize_bayes_column,
    _summarize_uniform_pvalues,
)


@settings(max_examples=120, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2),
            st.just(float("nan")),
        ),
        min_size=0,
        max_size=500,
    )
)
def test_summarize_uniform_pvalues_bounds(pvals):
    arr = np.array(pvals, dtype=float)
    res = _summarize_uniform_pvalues("x", arr, bins=10, alpha=0.05)
    if res["n"] == 0:
        assert np.isnan(res["ks_D"])
        assert np.isnan(res["chi2"])
        return

    for key in [
        "ks_D",
        "ks_p",
        "chi2",
        "chi2_p",
        "frac_le_0.01",
        "frac_le_0.05",
        "frac_le_0.10",
        "q10",
        "q50",
        "q90",
    ]:
        assert key in res

    assert 0.0 <= res["ks_D"] <= 1.0
    assert 0.0 <= res["ks_p"] <= 1.0
    assert res["chi2"] >= 0.0
    assert 0.0 <= res["chi2_p"] <= 1.0
    assert 0.0 <= res["frac_le_0.01"] <= 1.0
    assert 0.0 <= res["frac_le_0.05"] <= 1.0
    assert 0.0 <= res["frac_le_0.10"] <= 1.0
    assert 0.0 <= res["q10"] <= 1.0
    assert 0.0 <= res["q50"] <= 1.0
    assert 0.0 <= res["q90"] <= 1.0
    assert res["q10"] <= res["q50"] <= res["q90"]


def test_summarize_uniform_pvalues_empty():
    res = _summarize_uniform_pvalues(
        "x", np.array([], dtype=float), bins=10, alpha=0.05
    )
    assert res["n"] == 0
    assert np.isnan(res["ks_D"])
    assert np.isnan(res["chi2"])


def test_summarize_uniform_pvalues_drops_invalid_pvalues():
    arr = np.array([0.0, 0.25, 1.0, -0.1, 1.2, np.nan, np.inf], dtype=float)
    res = _summarize_uniform_pvalues("x", arr, bins=5, alpha=0.05)

    assert res["n"] == 3
    assert 0.0 <= res["ks_D"] <= 1.0
    assert 0.0 <= res["ks_p"] <= 1.0


def test_evaluate_null_columns_adds_legacy_isotonic_columns_once():
    df = pd.DataFrame(
        {
            "presence_p": [0.1],
            "presence_iso": [0.2],
            "copynumber_iso": [0.3],
        }
    )

    assert _evaluate_null_columns(df, ["presence_p", "presence_iso"]) == [
        "presence_p",
        "presence_iso",
        "copynumber_iso",
    ]


def test_format_uniform_and_bayes_summaries():
    uniform = _summarize_uniform_pvalues(
        "presence", np.array([0.1, 0.5, 0.9], dtype=float), bins=3, alpha=0.05
    )
    text = _format_uniform_summary(uniform)

    assert text.startswith("- presence: n=3")
    assert "KS D=" in text
    assert "q10/50/90=" in text

    bayes = _summarize_bayes_column(
        "presence_bayes", np.array([0.01, 0.2, np.nan, np.inf], dtype=float)
    )
    assert bayes == {"name": "presence_bayes", "n": 2, "frac_le_0.05": 0.5}
