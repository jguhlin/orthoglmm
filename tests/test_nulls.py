from __future__ import annotations

import orthoglmm.null_calibration as null_calibration
import orthoglmm.null_covariance as null_covariance
import orthoglmm.null_simulation as null_simulation
import orthoglmm.nulls as nulls


EXPECTED_EXPORTS_BY_MODULE = {
    null_calibration: (
        "IsotonicCalibrator",
        "_mid_p",
        "apply_isotonic_calibrator",
        "build_calibrator_from_null_dirs",
        "collect_calibrator_pairs",
        "fit_isotonic_calibrator",
        "isotonic_decreasing_fit",
        "lambda_null_quantile",
        "mid_p_upper",
    ),
    null_covariance: (
        "build_null_covariance",
        "estimate_pagels_lambda",
        "lambda_loss",
    ),
    null_simulation: (
        "is_binary_trait",
        "simulate_lambda_nulls",
        "simulate_liability_threshold_nulls",
        "simulate_rank_matched_nulls",
    ),
}


def test_nulls_facade_exports_public_helpers():
    expected_exports = {
        name for names in EXPECTED_EXPORTS_BY_MODULE.values() for name in names
    }

    assert set(nulls.__all__) == expected_exports
    for name in expected_exports:
        assert getattr(nulls, name) is not None


def test_nulls_facade_preserves_split_module_identities():
    for source_module, names in EXPECTED_EXPORTS_BY_MODULE.items():
        for name in names:
            assert getattr(nulls, name) is getattr(source_module, name)
