from __future__ import annotations

import orthoglmm.null_calibration as null_calibration
import orthoglmm.null_covariance as null_covariance
import orthoglmm.null_simulation as null_simulation
import orthoglmm.nulls as nulls


def test_nulls_facade_exports_public_helpers():
    expected_exports = {
        "IsotonicCalibrator",
        "_mid_p",
        "apply_isotonic_calibrator",
        "build_calibrator_from_null_dirs",
        "build_null_covariance",
        "collect_calibrator_pairs",
        "estimate_pagels_lambda",
        "fit_isotonic_calibrator",
        "is_binary_trait",
        "isotonic_decreasing_fit",
        "lambda_loss",
        "lambda_null_quantile",
        "mid_p_upper",
        "simulate_lambda_nulls",
        "simulate_liability_threshold_nulls",
        "simulate_rank_matched_nulls",
    }

    assert set(nulls.__all__) == expected_exports
    for name in expected_exports:
        assert getattr(nulls, name) is not None


def test_nulls_facade_preserves_split_module_identities():
    assert nulls.build_null_covariance is null_covariance.build_null_covariance
    assert nulls.estimate_pagels_lambda is null_covariance.estimate_pagels_lambda
    assert nulls.lambda_loss is null_covariance.lambda_loss
    assert nulls.simulate_lambda_nulls is null_simulation.simulate_lambda_nulls
    assert nulls.is_binary_trait is null_simulation.is_binary_trait
    assert (
        nulls.simulate_liability_threshold_nulls
        is null_simulation.simulate_liability_threshold_nulls
    )
    assert (
        nulls.simulate_rank_matched_nulls is null_simulation.simulate_rank_matched_nulls
    )
    assert nulls.IsotonicCalibrator is null_calibration.IsotonicCalibrator
    assert nulls.apply_isotonic_calibrator is null_calibration.apply_isotonic_calibrator
    assert nulls.isotonic_decreasing_fit is null_calibration.isotonic_decreasing_fit
    assert nulls.mid_p_upper is null_calibration.mid_p_upper
