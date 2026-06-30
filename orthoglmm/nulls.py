"""Compatibility facade for null simulation and calibration utilities."""

from __future__ import annotations

from orthoglmm.null_calibration import (
    IsotonicCalibrator,
    _mid_p,
    apply_isotonic_calibrator,
    build_calibrator_from_null_dirs,
    collect_calibrator_pairs,
    fit_isotonic_calibrator,
    isotonic_decreasing_fit,
    lambda_null_quantile,
    mid_p_upper,
)
from orthoglmm.null_covariance import (
    build_null_covariance,
    estimate_pagels_lambda,
    lambda_loss,
)
from orthoglmm.null_simulation import (
    is_binary_trait,
    simulate_lambda_nulls,
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
)

__all__ = [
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
]
