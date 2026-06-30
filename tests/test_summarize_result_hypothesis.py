import importlib.util
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

repo_root = Path(__file__).resolve().parents[1]
mod_path = repo_root / "summarize_result.py"
spec = importlib.util.spec_from_file_location("summarize_result", str(mod_path))
sr = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(sr)  # type: ignore
_fmt = sr._fmt
_significance_from_ci = sr._significance_from_ci
_tail_probability_line = sr._tail_probability_line


@settings(max_examples=150, deadline=None)
@given(
    st.one_of(
        st.none(),
        st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.text(min_size=0, max_size=20),
    )
)
def test_fmt_returns_string(x):
    out = _fmt(x)
    assert isinstance(out, str)


@settings(max_examples=150, deadline=None)
@given(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e3, max_value=1e3))
def test_fmt_numeric_roundtrip(x):
    out = _fmt(x, ndigits=6)
    if out == "NaN":
        return
    float(out)


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_significance_from_ci_basic(data):
    lo = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10)
    )
    hi = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10)
    )
    if lo > hi:
        lo, hi = hi, lo
    ref = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-10, max_value=10)
    )

    sig = _significance_from_ci(lo, hi, ref)
    assert sig in {
        "+ (CI entirely above reference)",
        "- (CI entirely below reference)",
        "ns (CI overlaps reference)",
    }


def test_significance_from_ci_handles_nan():
    assert _significance_from_ci(float("nan"), 1.0, 0.0) is None
    assert _significance_from_ci(0.0, float("nan"), 0.0) is None


@pytest.mark.parametrize(
    "p_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        1.01,
        "not-a-number",
    ],
)
def test_tail_probability_line_warns_on_invalid_pvalues(p_value):
    with pytest.warns(RuntimeWarning, match="invalid Bayesian p-value"):
        line = _tail_probability_line("Bayesian", p_value, 0.05)

    assert line == "  Bayesian: NaN -> invalid"


@pytest.mark.parametrize(
    ("p_value", "expected"),
    [
        (0.0, "  Bayesian: 0 -> sig"),
        (1.0, "  Bayesian: 1 -> ns"),
    ],
)
def test_tail_probability_line_handles_boundary_pvalues(p_value, expected):
    assert _tail_probability_line("Bayesian", p_value, 0.05) == expected


def test_summarize_includes_main_node_and_provenance_sections():
    text = sr.summarize(
        {
            "orthogroup_id": "OG1",
            "gene_presence_enrichment": {
                "effect_logit": 0.5,
                "ci_logit": [0.1, 0.9],
                "bayes_two_sided": 0.01,
                "convergence": {"final_loss": 3.0},
            },
            "canary_null": {
                "presence": [
                    {"bayes_two_sided": 0.2},
                    {"bayes_two_sided": 0.5},
                ]
            },
            "node_summary": {"tested": 2, "hits": 1},
            "node_tests": [
                {
                    "node_id": 3,
                    "clade_effect": 1.0,
                    "clade_ci_low": 0.2,
                    "clade_ci_high": 1.8,
                    "clade_bayes_two_sided": 0.02,
                }
            ],
            "input_fingerprint": {
                "sha256": "abc",
                "summary": {"n_species": 4, "presence_sum": 2, "copynumber_sum": 3},
            },
        },
        alpha=0.05,
        emp_alpha=0.1,
        markdown=False,
        metrics_csv=None,
    )

    assert "Summary for OG1" in text
    assert "Gene presence ~ phenotype" in text
    assert "empirical p (perm)" in text
    assert "Node Summary" in text
    assert "node 3:" in text
    assert "input sha256: abc" in text
    assert "Interpretation Guide" in text


def test_summarize_warns_on_invalid_canary_pvalue():
    result = {
        "orthogroup_id": "OG_bad_null",
        "gene_presence_enrichment": {
            "effect_logit": 0.5,
            "ci_logit": [0.1, 0.9],
            "bayes_two_sided": 0.01,
        },
        "canary_null": {"presence": [{"bayes_two_sided": "not-a-number"}]},
    }

    with pytest.warns(RuntimeWarning) as recorded:
        text = sr.summarize(
            result,
            alpha=0.05,
            emp_alpha=0.1,
            markdown=False,
            metrics_csv=None,
        )

    assert "Gene presence ~ phenotype" in text
    messages = "\n".join(str(w.message) for w in recorded)
    assert "failed to compute empirical gate for presence" in messages
    assert "invalid Bayesian two-sided tail prob p-value" in messages
