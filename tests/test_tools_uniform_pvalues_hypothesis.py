import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.tools import _summarize_uniform_pvalues


@settings(max_examples=120, deadline=None)
@given(st.lists(st.one_of(st.floats(allow_nan=False, allow_infinity=False, min_value=-1, max_value=2), st.just(float("nan"))), min_size=0, max_size=500))
def test_summarize_uniform_pvalues_bounds(pvals):
    arr = np.array(pvals, dtype=float)
    res = _summarize_uniform_pvalues("x", arr, bins=10, alpha=0.05)
    if res["n"] == 0:
        assert np.isnan(res["ks_D"])
        assert np.isnan(res["chi2"])
        return

    for key in ["ks_D", "ks_p", "chi2", "chi2_p", "frac_le_0.01", "frac_le_0.05", "frac_le_0.10", "q10", "q50", "q90"]:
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
    res = _summarize_uniform_pvalues("x", np.array([], dtype=float), bins=10, alpha=0.05)
    assert res["n"] == 0
    assert np.isnan(res["ks_D"])
    assert np.isnan(res["chi2"])


def test_summarize_uniform_pvalues_drops_invalid_pvalues():
    arr = np.array([0.0, 0.25, 1.0, -0.1, 1.2, np.nan, np.inf], dtype=float)
    res = _summarize_uniform_pvalues("x", arr, bins=5, alpha=0.05)

    assert res["n"] == 3
    assert 0.0 <= res["ks_D"] <= 1.0
    assert 0.0 <= res["ks_p"] <= 1.0
