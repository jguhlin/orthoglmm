import json

from jax import random as jrandom
import numpy as np
import pytest

from orthoglmm.nulls import (
    IsotonicCalibrator,
    apply_isotonic_calibrator,
    build_calibrator_from_null_dirs,
    build_null_covariance,
    collect_calibrator_pairs,
    estimate_pagels_lambda,
    fit_isotonic_calibrator,
    is_binary_trait,
    isotonic_decreasing_fit,
    lambda_loss,
    mid_p_upper,
    simulate_lambda_nulls,
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
)


def test_isotonic_decreasing_fit_monotone_and_breakpoints():
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([0.9, 0.7, 0.8, 0.4, 0.2], dtype=float)
    zx, zy = isotonic_decreasing_fit(x, y)
    # should be non-increasing
    assert np.all(np.diff(zy) <= 1e-12)
    # compressed length less than or equal original
    assert len(zx) <= len(x)
    # interpolation respects ends
    z_interp = apply_isotonic_calibrator(
        np.array([1, 5], dtype=float), {"z": zx, "p": zy}
    )
    assert np.isclose(z_interp[0], zy[0])
    assert np.isclose(z_interp[-1], zy[-1])


def test_apply_isotonic_calibrator_clips_degenerate_interpolation():
    calibrator = {
        "z": np.array([0.0, 0.0, 2.2250738585e-313], dtype=float),
        "p": np.array([0.0, 1.0, 0.0], dtype=float),
    }

    out = apply_isotonic_calibrator(np.array([5e-324], dtype=float), calibrator)

    assert np.all(np.isfinite(out))
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_mid_p_upper_matches_manual_count():
    pool = [0.1, 0.2, 0.2, 0.5]
    obs = 0.2
    p = mid_p_upper(obs, pool)
    gt = 1  # only 0.5 greater
    eq = 2  # two equal to 0.2
    expected = (1 + gt + 0.5 * eq) / (1 + len(pool))
    assert np.isclose(p, expected)


def test_build_null_covariance_clamps_lambda_and_adds_jitter():
    cov = np.array([[2.0, 0.5], [0.5, 3.0]], dtype=float)

    low = build_null_covariance(cov, -10.0, jitter=1e-3)
    high = build_null_covariance(cov, 10.0, jitter=1e-3)

    np.testing.assert_allclose(low, np.eye(2) * 1.001, rtol=0, atol=1e-12)
    np.testing.assert_allclose(high, cov + np.eye(2) * 1e-3, rtol=0, atol=1e-12)


def test_lambda_loss_returns_inf_for_non_positive_definite_covariance():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=float)

    assert np.isinf(lambda_loss(1.0, np.array([0.0, 1.0]), cov, jitter=0.0))


def test_estimate_pagels_lambda_returns_bounded_value():
    lam, result = estimate_pagels_lambda(np.array([0.0, 1.0, -1.0]), np.eye(3))

    assert 0.0 <= lam <= 1.0
    assert result is not None


def test_simulate_lambda_nulls_shape():
    sims = simulate_lambda_nulls(jrandom.PRNGKey(0), 4, np.eye(3), 0.5)

    assert sims.shape == (3, 4)
    assert np.all(np.isfinite(np.asarray(sims)))


def test_is_binary_trait_handles_empty_nan_and_binary_values():
    assert is_binary_trait(np.array([0.0, 1.0, np.nan]))
    assert not is_binary_trait(np.array([np.nan]))
    assert not is_binary_trait(np.array([0.0, 2.0]))


def test_liability_threshold_nulls_validate_binary_and_case_control_requirements():
    with pytest.raises(ValueError, match="binary"):
        simulate_liability_threshold_nulls(
            np.array([0.0, 2.0]), np.eye(2), 0.0, 1, np.random.default_rng(1)
        )
    with pytest.raises(ValueError, match="one case and one control"):
        simulate_liability_threshold_nulls(
            np.ones(3), np.eye(3), 0.0, 1, np.random.default_rng(1)
        )


def test_liability_threshold_nulls_zero_sims_has_expected_shape():
    sims = simulate_liability_threshold_nulls(
        np.array([1.0, 0.0, 0.0]), np.eye(3), 0.0, 0, np.random.default_rng(1)
    )

    assert sims.shape == (0, 3)


def test_rank_matched_nulls_validate_finite_values_and_zero_sims_shape():
    with pytest.raises(ValueError, match="finite"):
        simulate_rank_matched_nulls(
            np.array([1.0, np.nan]), np.eye(2), 0.0, 1, np.random.default_rng(1)
        )

    sims = simulate_rank_matched_nulls(
        np.array([3.0, 1.0]), np.eye(2), 0.0, 0, np.random.default_rng(1)
    )
    assert sims.shape == (0, 2)


def test_fit_isotonic_calibrator_returns_applyable_dataclass():
    calibrator = fit_isotonic_calibrator(
        null_z=np.array([-1.0, 0.0, 1.0]), real_z=np.array([-0.5, 0.5])
    )

    assert isinstance(calibrator, IsotonicCalibrator)
    out = calibrator.apply(np.array([-0.5, 0.5]))
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))


def test_collect_calibrator_pairs_reads_presence_and_copynumber(tmp_path):
    null_dir = tmp_path / "nulls"
    null_dir.mkdir()
    payload = {
        "gene_presence_enrichment": {"stat_z_beta": 0.2},
        "gene_copynumber_enrichment": {"stat_z_beta": 1.0},
        "canary_null": {
            "presence": [{"stat_z_beta": 0.1}, {"stat_z_beta": 0.3}],
            "copynumber": [{"stat_z_beta": 0.5}, {"stat_z_beta": 1.5}],
        },
    }
    (null_dir / "NULL_0001.json").write_text(json.dumps(payload), encoding="utf-8")

    pairs = collect_calibrator_pairs([null_dir])

    assert pairs["presence"] == [(0.2, mid_p_upper(0.2, [0.1, 0.3]))]
    assert pairs["copynumber"] == [(1.0, mid_p_upper(1.0, [0.5, 1.5]))]


def test_collect_calibrator_pairs_warns_for_invalid_json(tmp_path):
    null_dir = tmp_path / "nulls"
    null_dir.mkdir()
    (null_dir / "NULL_bad.json").write_text("{", encoding="utf-8")
    (null_dir / "NULL_list.json").write_text("[]", encoding="utf-8")

    with pytest.warns(RuntimeWarning, match="Skipping"):
        pairs = collect_calibrator_pairs([null_dir])

    assert pairs == {"presence": [], "copynumber": []}


def test_build_calibrator_from_null_dirs_returns_none_for_empty_and_grids_for_pairs(
    tmp_path,
):
    empty = build_calibrator_from_null_dirs([tmp_path / "missing"])
    assert empty["presence"] is None
    assert empty["copynumber"] is None
    assert empty["n_points"] == {"presence": 0, "copynumber": 0}

    null_dir = tmp_path / "nulls"
    null_dir.mkdir()
    for i, z in enumerate([0.2, 1.0]):
        payload = {
            "gene_presence_enrichment": {"stat_z_beta": z},
            "canary_null": {"presence": [{"stat_z_beta": 0.0}, {"stat_z_beta": 0.5}]},
        }
        (null_dir / f"NULL_{i}.json").write_text(json.dumps(payload), encoding="utf-8")

    out = build_calibrator_from_null_dirs([null_dir])

    assert out["n_points"]["presence"] == 2
    assert out["presence"] is not None
    assert set(out["presence"]) == {"z", "p"}
