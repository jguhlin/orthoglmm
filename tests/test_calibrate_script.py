import json
from pathlib import Path
import subprocess
import sys
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from calibrate_script_facade import (
    _CALIBRATE_PATH,
    _MODULE,
    _SUBPROCESS_ENV,
    _build_solver_bin_metadata,
    _select_representatives_by_bin,
    _write_tiny_parametric_calibration_inputs,
    package_build_parser,
)
from orthoglmm.nulls import (
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
)


def test_build_parser_uses_package_parser():
    assert _MODULE.build_parser is package_build_parser


def test_parametric_null_mode_resolution_and_guard_helpers():
    args = Namespace(null_mode="mix", null_mix=" Pagel, iid ,clade ")
    assert _MODULE._resolve_parametric_null_modes(args) == ["pagel", "iid", "clade"]

    with pytest.raises(ValueError, match="--null-mix"):
        _MODULE._resolve_parametric_null_modes(
            Namespace(null_mode="mix", null_mix=None)
        )
    with pytest.raises(ValueError, match="Unsupported null mode"):
        _MODULE._resolve_parametric_null_modes(
            Namespace(null_mode="bad", null_mix=None)
        )

    obs_sd, guard = _MODULE._parametric_guard_info(
        np.array([0.0, 3.0, 6.0], dtype=float), n_eff=10.0
    )
    assert obs_sd > 2.0
    assert guard["enabled"] is True
    assert guard["reasons"] == ["low_neff", "inflated_sd"]
    assert guard["scale_factor"] == obs_sd

    obs_sd, guard = _MODULE._parametric_guard_info(
        np.array([0.0, 0.5, 1.0], dtype=float), n_eff=30.0
    )
    assert guard == {"enabled": False, "reasons": [], "scale_factor": 1.0}


def test_parametric_clade_block_map_and_midp_count_accumulator(
    monkeypatch: pytest.MonkeyPatch,
):
    args = Namespace(species_tree="tree.nwk", clade_blocks=2)
    monkeypatch.setattr(
        _MODULE,
        "derive_clade_blocks",
        lambda *args, **kwargs: [np.array([0, 2]), np.array([1])],
    )

    block_map, n_blocks = _MODULE._parametric_clade_block_map(
        args=args,
        species_list=["A", "B", "C", "D"],
        n_species=4,
        mode_sequence=["clade"],
    )

    np.testing.assert_array_equal(block_map, np.array([0, 1, 0, 2]))
    assert n_blocks == 3

    no_map, no_blocks = _MODULE._parametric_clade_block_map(
        args=args,
        species_list=None,
        n_species=4,
        mode_sequence=["pagel"],
    )
    assert no_map is None
    assert no_blocks == 0

    with pytest.raises(ValueError, match="species_list"):
        _MODULE._parametric_clade_block_map(
            args=args,
            species_list=None,
            n_species=4,
            mode_sequence=["clade"],
        )

    gt = np.zeros(3, dtype=np.int64)
    eq = np.zeros(3, dtype=np.int64)
    abs_obs = np.array([0.5, 1.0, 2.0], dtype=float)
    chunk = np.array([-1.0, 0.5, 2.5], dtype=float)
    _MODULE._accumulate_midp_counts_from_chunk(
        gt=gt, eq=eq, abs_obs=abs_obs, chunk_scaled=chunk
    )
    np.testing.assert_array_equal(gt, np.array([2, 1, 1]))
    np.testing.assert_array_equal(eq, np.array([1, 1, 0]))


def test_liability_threshold_nulls_preserve_binary_case_count():
    observed = np.array([1, 0, 0, 1, 0], dtype=float)
    sims = simulate_liability_threshold_nulls(
        observed, np.eye(5), 0.5, 8, np.random.default_rng(3)
    )

    assert sims.shape == (8, 5)
    assert set(np.unique(sims)).issubset({0.0, 1.0})
    assert set(np.sum(sims, axis=1)) == {float(np.sum(observed))}


def test_rank_matched_nulls_preserve_observed_values():
    observed = np.array([3.0, 1.0, 2.0, 8.0], dtype=float)
    sims = simulate_rank_matched_nulls(
        observed, np.eye(4), 0.25, 6, np.random.default_rng(4)
    )

    assert sims.shape == (6, 4)
    for row in sims:
        np.testing.assert_array_equal(np.sort(row), np.sort(observed))


def test_solver_bin_metadata_and_representatives_are_seed_stable():
    predictor_map = {
        "OG1": (np.array([1, 0, 0, 0]), np.array([1, 0, 0, 0])),
        "OG2": (np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0])),
        "OG3": (np.array([1, 1, 1, 0]), np.array([0, 1, 2, 3])),
    }
    meta, payload = _build_solver_bin_metadata(
        predictor_map,
        {"OG1", "OG2", "OG3"},
        presence_bins=4,
        copy_bins=2,
    )
    selected_a = _select_representatives_by_bin(
        meta["presence_absence"], n_select=2, reps_per_bin=1, seed=7
    )
    selected_b = _select_representatives_by_bin(
        meta["presence_absence"], n_select=2, reps_per_bin=1, seed=7
    )

    assert payload["presence_absence"]["n_bins"] == 4
    assert payload["copy_number"]["n_bins"] == 2
    assert selected_a == selected_b
    assert sum(len(v) for v in selected_a.values()) <= 2


def test_representative_selection_prefers_p_neutral_ogs_with_high_p_fallback():
    mode_meta = {
        "signal": {"bin": "p01", "valid_representative": True, "observed_raw_p": 1e-8},
        "neutral": {"bin": "p01", "valid_representative": True, "observed_raw_p": 0.8},
        "weak": {"bin": "p02", "valid_representative": True, "observed_raw_p": 0.04},
        "less_weak": {
            "bin": "p02",
            "valid_representative": True,
            "observed_raw_p": 0.09,
        },
    }

    selected = _select_representatives_by_bin(
        mode_meta,
        n_select=2,
        reps_per_bin=1,
        seed=7,
        min_raw_p=0.1,
    )

    assert selected["p01"] == ["neutral"]
    assert selected["p02"] == ["less_weak"]


def _run_parametric_backend(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    prep_path, gw_path = _write_tiny_parametric_calibration_inputs(tmp_path)
    return subprocess.run(
        [
            sys.executable,
            str(_CALIBRATE_PATH),
            "--genome-wide",
            str(gw_path),
            "--prep-npz",
            str(prep_path),
            "--calibration-backend",
            "parametric",
            "--n-null",
            "8",
            "--null-batch-size",
            "4",
            "--out-prefix",
            str(tmp_path / "cal"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )


def _assert_parametric_output_columns(out_df: pd.DataFrame) -> None:
    for col in (
        "fdr",
        "p_value_calibrated",
        "feature_id",
        "feature_type",
        "model_family",
        "effect",
        "direction",
        "empirical_p",
        "empirical_q",
        "n_species",
        "n_trait_positive",
        "n_trait_negative",
        "n_null_replicates",
        "calibration_mode",
        "calibration_status",
        "convergence_status",
        "species_mask_id",
        "settings_hash",
        "tree_hash",
        "trait_hash",
        "dedup_signature",
    ):
        assert col in out_df.columns


def _assert_parametric_diagnostic_metrics(
    cal_payload: dict, out_df: pd.DataFrame
) -> None:
    np.testing.assert_allclose(out_df["empirical_p"], out_df["p_val_calibrated"])
    np.testing.assert_allclose(out_df["empirical_q"], out_df["fdr"])
    assert set(out_df["calibration_status"]) == {"diagnostic_only"}
    assert set(out_df["n_species"]) == {3}
    for col in (
        "ks_d_raw",
        "ks_p_raw",
        "ks_n_raw",
        "ks_d_calibrated",
        "ks_p_calibrated",
        "ks_n_calibrated",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ):
        assert col in out_df.columns
    assert set(out_df["ks_n_raw"]) == {2}
    assert set(out_df["ks_n_calibrated"]) == {2}

    mode_payload = cal_payload["modes"]["presence_absence"]
    assert "ks_d_raw" in mode_payload
    assert "ks_p_raw" in mode_payload
    assert "ks_d_calibrated" in mode_payload
    assert "ks_p_calibrated" in mode_payload
    assert "lambda_gc_90_raw" in mode_payload
    assert "lambda_gc_90_calibrated" in mode_payload


def test_parametric_backend_marks_output_diagnostic_only(tmp_path: Path):
    proc = _run_parametric_backend(tmp_path)

    assert proc.returncode == 0, proc.stderr
    assert "diagnostic-only" in proc.stderr

    cal_payload = json.loads((tmp_path / "cal_calibrator.json").read_text())
    assert cal_payload["calibration_backend"] == "parametric"
    assert cal_payload["diagnostic_only"] is True

    out_df = pd.read_csv(tmp_path / "cal_genome_wide_stats.csv")
    _assert_parametric_output_columns(out_df)
    _assert_parametric_diagnostic_metrics(cal_payload, out_df)
