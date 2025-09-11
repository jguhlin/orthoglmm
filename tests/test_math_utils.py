import importlib.util
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
mod_path = repo_root / "summarize_result.py"
spec = importlib.util.spec_from_file_location("summarize_result", str(mod_path))
sr = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(sr)  # type: ignore
_significance_from_ci = sr._significance_from_ci


def test_significance_from_ci_positive():
    assert _significance_from_ci(0.1, 0.5, 0.0) == "+ (CI entirely above reference)"


def test_significance_from_ci_negative():
    assert _significance_from_ci(-1.2, -0.2, 0.0) == "- (CI entirely below reference)"


def test_significance_from_ci_overlap():
    assert _significance_from_ci(-0.2, 0.2, 0.0) == "ns (CI overlaps reference)"
