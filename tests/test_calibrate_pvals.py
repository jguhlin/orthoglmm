import numpy as np
import pandas as pd
from scipy.stats import genpareto

from orthoglmm.calibrate_pvals import (
    apply_score_empirical_fields,
    apply_tail_fields,
    empty_pval_add_columns,
    flatten_mode_null_pool,
    pool_for_calibration_row,
    tail_extrapolated_p,
)


def _explicit_mid_p_from_abs(obs: float, null_pool: list[float]) -> float:
    abs_obs = abs(float(obs))
    abs_null = np.abs(np.asarray(null_pool, dtype=float))
    greater = np.sum(abs_null > abs_obs)
    equal = np.sum(abs_null == abs_obs)
    return float((1.0 + greater + 0.5 * equal) / (1.0 + abs_null.size))


def _explicit_bh(pvals: np.ndarray) -> np.ndarray:
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    ranked = sorted_p * len(sorted_p) / np.arange(1, len(sorted_p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def test_empty_pval_add_columns_initializes_expected_statuses_and_values():
    out = empty_pval_add_columns(pd.DataFrame({"orthogroup_id": ["OG1"]}))

    assert out["pval_adds_version"].tolist() == ["v1"]
    assert out["score_status"].tolist() == ["not_computed"]
    assert out["score_empirical_status"].tolist() == ["not_computed"]
    assert out["tail_fit_status"].tolist() == ["not_computed"]
    assert np.isnan(out.loc[0, "score_p_empirical"])
    assert np.isnan(out.loc[0, "p_tail_extrapolated"])


def test_pool_for_calibration_row_resolves_bin_and_global_fallback_labels():
    pools = {
        "presence_absence": {
            "global": [0.0],
            "low": [1.0, 2.0],
            "high": [3.0],
        }
    }

    np.testing.assert_allclose(
        flatten_mode_null_pool(pools, "presence_absence"), [0.0, 1.0, 2.0, 3.0]
    )
    np.testing.assert_allclose(
        pool_for_calibration_row(pools, "presence_absence", "presence_absence:low"),
        [1.0, 2.0],
    )
    np.testing.assert_allclose(
        pool_for_calibration_row(
            pools, "presence_absence", "presence_absence:low:global"
        ),
        [0.0, 1.0, 2.0, 3.0],
    )


def test_apply_score_empirical_fields_matches_mid_p_and_bh_formulas():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3", "OG4"],
            "test_mode": ["presence_absence"] * 4,
            "calibration_bin": ["binA"] * 4,
            "score_z": [2.0, -3.0, np.nan, 1.0],
        }
    )
    pool = [-3.0, -2.0, 0.0, 2.0, 4.0]
    out = apply_score_empirical_fields(
        df.copy(), score_pools={"presence_absence": {"binA": pool}}
    )

    expected_p = np.array(
        [
            _explicit_mid_p_from_abs(2.0, pool),
            _explicit_mid_p_from_abs(-3.0, pool),
            np.nan,
            _explicit_mid_p_from_abs(1.0, pool),
        ]
    )
    np.testing.assert_allclose(
        out["score_p_empirical"].to_numpy(), expected_p, rtol=0, atol=1e-12
    )
    ok = out["score_empirical_status"].eq("ok").to_numpy()
    expected_q = np.full(len(out), np.nan)
    expected_q[ok] = _explicit_bh(expected_p[ok])
    np.testing.assert_allclose(
        out["score_q_empirical"].to_numpy(),
        expected_q,
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    assert out["score_empirical_status"].tolist() == [
        "ok",
        "ok",
        "score_missing",
        "ok",
    ]


def test_tail_extrapolated_p_matches_fitted_gpd_survival_formula():
    pool = np.arange(1.0, 5001.0)
    obs = 5200.0

    p_val, status, n_tail, threshold = tail_extrapolated_p(obs, pool)

    exceed = pool[pool > threshold] - threshold
    shape, loc, scale = genpareto.fit(exceed, floc=0.0)
    expected = float(
        (exceed.size / pool.size)
        * genpareto.sf(obs - threshold, shape, loc=loc, scale=scale)
    )
    expected = min(max(expected, np.nextafter(0.0, 1.0)), 1.0)
    assert status == "ok_gpd_95pct"
    assert n_tail == exceed.size
    np.testing.assert_allclose(p_val, expected, rtol=0, atol=1e-12)


def test_apply_tail_fields_reports_missing_and_below_threshold_diagnostics():
    pool = np.arange(1.0, 5001.0)
    df = pd.DataFrame(
        {
            "test_mode": ["presence_absence"] * 3,
            "calibration_bin": ["binA"] * 3,
            "z_score": [5200.0, 10.0, np.nan],
        }
    )

    out = apply_tail_fields(
        df.copy(), z_pools={"presence_absence": {"binA": pool.tolist()}}
    )

    assert out["tail_fit_status"].tolist() == [
        "ok_gpd_95pct",
        "below_tail_threshold",
        "observed_stat_missing",
    ]
    assert 0.0 < out.loc[0, "p_tail_extrapolated"] <= 1.0
    assert np.isnan(out.loc[1, "p_tail_extrapolated"])
    assert np.isnan(out.loc[2, "p_tail_extrapolated"])
