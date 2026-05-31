import importlib.util
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

repo_root = Path(__file__).resolve().parents[1]
mod_path = repo_root / "summarize_result.py"
spec = importlib.util.spec_from_file_location("summarize_result", str(mod_path))
sr = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(sr)  # type: ignore
_fmt = sr._fmt
_significance_from_ci = sr._significance_from_ci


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
