from orthoglmm.result_summary import _significance_from_ci


def test_significance_from_ci_positive():
    assert _significance_from_ci(0.1, 0.5, 0.0) == "+ (CI entirely above reference)"


def test_significance_from_ci_negative():
    assert _significance_from_ci(-1.2, -0.2, 0.0) == "- (CI entirely below reference)"


def test_significance_from_ci_overlap():
    assert _significance_from_ci(-0.2, 0.2, 0.0) == "ns (CI overlaps reference)"
