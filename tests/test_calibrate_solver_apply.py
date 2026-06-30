from __future__ import annotations

from argparse import Namespace

import numpy as np
import pandas as pd

from orthoglmm.calibrate_solver_apply import (
    apply_solver_pools_to_df,
    binned_solver_pool_payload,
    calibrate_binned_solver_rows,
    calibrate_global_solver_pool,
    init_solver_calibration_columns,
)


def _pooled_null(obs_z, null_pool, *, min_pool):
    if len(null_pool) < min_pool:
        return np.full_like(obs_z, np.nan, dtype=float), {"mode": "sparse"}
    return np.full_like(obs_z, 0.5, dtype=float), {"mode": "pooled"}


def _args(**overrides):
    values = {
        "solver_null_min_pool": 1,
        "solver_null_perms": 3,
        "solver_null_scheme": "phylo_matched",
        "solver_representative_min_raw_p": 0.0,
        "solver_reps_per_bin": 1,
    }
    values.update(overrides)
    return Namespace(**values)


def test_global_solver_pool_payload_and_columns():
    df = pd.DataFrame({"orthogroup_id": ["OG1"], "test_mode": ["presence_absence"]})
    state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG1", "OG2"],
    }

    initialized = init_solver_calibration_columns(df, state)
    assert initialized["calibration_null_scheme"].tolist() == ["liability"]
    assert initialized["calibration_null_binning"].tolist() == ["global"]

    p_cal, payload, lambda_raw, lambda_cal = calibrate_global_solver_pool(
        np.array([0.2, 1.0], dtype=float),
        np.array([-1.0, 0.0, 1.0], dtype=float),
        args=_args(solver_null_perms=5),
        state=state,
        mode_name="presence_absence",
        calibrate_mode_from_pooled_null=_pooled_null,
    )

    assert p_cal.tolist() == [0.5, 0.5]
    assert payload["solver_null_ogs"] == 2
    assert payload["solver_null_scheme_resolved"] == "liability"
    assert payload["solver_null_perms"] == 5
    assert payload["lambda_gc"] == lambda_raw
    assert payload["lambda_gc_calibrated"] == lambda_cal


def test_binned_solver_pool_rows_and_payload_track_fallbacks():
    sub = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "z_score": [0.2, 1.0, 2.0],
        }
    )
    mode_meta = {
        "presence_absence": {
            "OG1": {"bin": "b1"},
            "OG2": {"bin": "b2"},
        }
    }
    bin_pools = {"presence_absence": {"b1": [0.0, 0.5], "b2": [1.5]}}

    (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    ) = calibrate_binned_solver_rows(
        sub,
        mode_name="presence_absence",
        mode_meta=mode_meta,
        bin_pools=bin_pools,
        min_pool=2,
    )

    assert row_bins == [
        "presence_absence:b1",
        "presence_absence:b2:global_fallback",
        "unavailable",
    ]
    assert row_pool_sizes == [2, 3, 0]
    assert fallback_count == 1
    assert unavailable_count == 1
    assert global_pool.tolist() == [0.0, 0.5, 1.5]
    assert np.isfinite(p_cal[:2]).all()
    assert np.isnan(p_cal[2])

    payload = binned_solver_pool_payload(
        args=_args(solver_null_perms=4, solver_reps_per_bin=2),
        state={"resolved_scheme": "liability", "resolved_binning": "matched"},
        mode_name="presence_absence",
        selected_by_mode={"presence_absence": {"b1": ["OG1"], "b2": ["OG2"]}},
        bin_payload={"presence_absence": {"edges": [0.0, 1.0]}},
        bin_pools=bin_pools,
        global_pool=global_pool,
        fallback_count=fallback_count,
        unavailable_count=unavailable_count,
        lambda_gc=1.5,
        lambda_gc_cal=0.9,
    )

    assert payload["solver_null_ogs"] == 2
    assert payload["global_fallback_rows"] == 1
    assert payload["unavailable_rows"] == 1
    assert payload["bins"]["b1"]["representative_ogs"] == ["OG1"]
    assert payload["lambda_gc_calibrated"] == 0.9


def test_apply_solver_pools_to_df_global_and_hybrid_paths():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG1", "OG2"],
            "test_mode": [
                "presence_absence",
                "presence_absence",
                "copy_number",
                "copy_number",
            ],
            "z_score": [0.2, 1.0, 0.3, 1.2],
        }
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "lam_hat": 0.2,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "p1"},
                "OG2": {"bin": "p2"},
            },
            "copy_number": {
                "OG1": {"bin": "c1"},
                "OG2": {"bin": "c2"},
            },
        },
        "bin_payload": {
            "presence_absence": {"edges": [0.0, 1.0]},
            "copy_number": {"edges": [0.0, 1.0]},
        },
        "selected_by_mode": {
            "presence_absence": {"p1": ["OG1"], "p2": ["OG2"]},
            "copy_number": {"c1": ["OG1"], "c2": ["OG2"]},
        },
    }
    pools = {
        "presence_absence": {"p1": [0.0, 0.5], "p2": [1.5]},
        "copy_number": {"c1": [0.0, 0.4], "c2": [0.8]},
    }

    out, payload, raw, cal, lam = apply_solver_pools_to_df(
        df, _args(), state, pools, calibrate_mode_from_pooled_null=_pooled_null
    )

    assert out["calibration_bin"].tolist() == [
        "presence_absence:p1",
        "presence_absence:p2",
        "copy_number:global",
        "copy_number:global",
    ]
    assert out["calibration_null_pool_size"].tolist() == [2, 1, 3, 3]
    assert payload["presence_absence"]["mode_null_binning"] == "matched"
    assert payload["copy_number"]["mode_null_binning"] == "global"
    assert payload["copy_number"]["source_bins"] == {"c1": 2, "c2": 1}
    assert set(raw) == {"presence_absence", "copy_number"}
    assert set(cal) == {"presence_absence", "copy_number"}
    assert lam == 0.2
