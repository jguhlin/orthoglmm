from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from orthoglmm import tools
from orthoglmm.task_manifest import _adaptive_target_pool_size


def _write_tiny_manifest_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["SpA", "SpB", "SpC", "SpD"], dtype=str),
        phylo_cov=np.eye(4, dtype=float),
        phenotype=np.array([1.0, 0.0, 1.0, 0.0], dtype=float),
        busco=np.array([]),
        covariates=np.empty((4, 0)),
        bridge_weights=np.ones(4, dtype=float),
        pc_covariates=np.empty((4, 0)),
        n_eff=np.array([4.0], dtype=float),
    )
    gw_path = tmp_path / "genome.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2", "OG2"],
            "test_mode": [
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
            ],
            "z_score": [0.2, 0.3, 0.8, 0.4],
            "wald_p": [0.8, 0.7, 0.4, 0.6],
        }
    ).to_csv(gw_path, index=False)
    count_path = tmp_path / "counts.tsv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "SpA": [1, 1],
            "SpB": [0, 1],
            "SpC": [0, 0],
            "SpD": [0, 0],
        }
    ).to_csv(count_path, sep="\t", index=False)
    tree_path = tmp_path / "species.nwk"
    tree_path.write_text(
        "((SpA:0.1,SpB:0.1):0.2,(SpC:0.1,SpD:0.1):0.2);",
        encoding="utf-8",
    )
    return prep_path, gw_path, count_path, tree_path


def _tiny_manifest_calibrate_args(
    prep_path: Path, gw_path: Path, count_path: Path, tree_path: Path
) -> list[str]:
    return [
        "--genome-wide",
        str(gw_path),
        "--prep-npz",
        str(prep_path),
        "--calibration-backend",
        "solver_permutation",
        "--count-matrix",
        str(count_path),
        "--species-tree",
        str(tree_path),
        "--solver-null-scheme",
        "fixed_trait_clade",
        "--solver-null-binning",
        "hybrid",
        "--solver-null-ogs",
        "2",
        "--solver-null-perms",
        "2",
        "--solver-null-min-pool",
        "1",
        "--solver-presence-bins",
        "2",
        "--solver-copy-bins",
        "2",
        "--solver-reps-per-bin",
        "1",
        "--rho-blend",
        "1.0",
        "--seed",
        "3",
        "--solver-null-n-chunks",
        "2",
        "--out-prefix",
        str(gw_path.with_name("cal")),
    ]


def test_task_manifest_cli_wrappers_and_summary(tmp_path: Path, capsys) -> None:
    prep_path, gw_path, count_path, tree_path = _write_tiny_manifest_inputs(tmp_path)
    task_dir = tmp_path / "tasks"
    tools.main(
        [
            "make-tasks",
            "--task-output-dir",
            str(task_dir),
            "--",
            *_tiny_manifest_calibrate_args(prep_path, gw_path, count_path, tree_path),
        ]
    )
    manifest_path = task_dir / "manifest.json"
    task_table = task_dir / "tasks.parquet"
    assert manifest_path.exists()
    assert task_table.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["manifest_version"] == "solver_null_manifest_v1"
    assert manifest["n_chunks"] == 2
    assert pd.read_parquet(task_table)["chunk_index"].nunique() == 2
    assert "Wrote task manifest" in capsys.readouterr().out

    tools.main(
        [
            "run-tasks",
            "--task-manifest",
            str(manifest_path),
            "--chunk-indices",
            "0",
            "--workers",
            "1",
            "--dry-run",
        ]
    )
    assert "Dry run: would run solver-null fit" in capsys.readouterr().out

    tools.main(
        [
            "run-tasks",
            "--task-manifest",
            str(manifest_path),
            "--workers",
            "1",
        ]
    )
    assert (task_dir / "chunks" / "chunk0.parquet").exists()
    assert (task_dir / "chunks" / "chunk1.parquet").exists()

    merged = tmp_path / "merged.parquet"
    tools.main(
        ["merge-null", "--task-manifest", str(manifest_path), "--out", str(merged)]
    )
    assert merged.exists()
    assert merged.with_suffix(".parquet.json").exists()

    apply_prefix = tmp_path / "applied"
    tools.main(
        [
            "apply-null",
            "--task-manifest",
            str(manifest_path),
            "--null-input",
            str(merged),
            "--out-prefix",
            str(apply_prefix),
        ]
    )
    applied = tmp_path / "applied_genome_wide_stats.csv"
    assert applied.exists()
    applied_df = pd.read_csv(applied)
    assert "empirical_p" in applied_df.columns
    assert "empirical_p_floor" in applied_df.columns
    assert "empirical_p_floor_censored" in applied_df.columns

    results = tmp_path / "results.csv"
    pd.DataFrame(
        {
            "test_mode": ["presence_absence", "copy_number"],
            "empirical_p": [0.2, 0.5],
            "empirical_q": [0.4, 0.5],
            "calibration_status": ["ok", "global_fallback"],
            "convergence_status": ["converged", "warning"],
            "settings_hash": ["abc", "abc"],
        }
    ).to_csv(results, index=False)
    summary_path = tmp_path / "summary.json"
    tools.main(["summarize", "--results", str(results), "--out", str(summary_path)])
    summary_payload = json.loads(summary_path.read_text())
    assert summary_payload["row_count"] == 2
    assert summary_payload["calibration_status_counts"] == {
        "ok": 1,
        "global_fallback": 1,
    }
    results_parquet = tmp_path / "results.parquet"
    pd.read_csv(results).to_parquet(results_parquet, index=False)
    summary_parquet_path = tmp_path / "summary_parquet.json"
    tools.main(
        [
            "summarize",
            "--results",
            str(results_parquet),
            "--out",
            str(summary_parquet_path),
        ]
    )
    assert json.loads(summary_parquet_path.read_text())["row_count"] == 2


def test_plan_adaptive_nulls_writes_pool_plan_and_extra_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prep_path, gw_path, count_path, tree_path = _write_tiny_manifest_inputs(tmp_path)
    task_dir = tmp_path / "pilot_tasks"
    tools.main(
        [
            "make-tasks",
            "--task-output-dir",
            str(task_dir),
            "--",
            *_tiny_manifest_calibrate_args(prep_path, gw_path, count_path, tree_path),
        ]
    )
    manifest_path = task_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    tasks = pd.read_parquet(task_dir / "tasks.parquet")
    assert "compatibility_hash" in tasks.columns
    assert manifest["compatibility_hash"]

    pilot = tmp_path / "pilot_calibrated.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG1", "OG2"],
            "test_mode": [
                "presence_absence",
                "presence_absence",
                "copy_number",
                "copy_number",
            ],
            "calibration_bin": [
                "presence_absence:0.00_0.50",
                "presence_absence:0.50_1.00",
                "copy_number:global",
                "copy_number:global",
            ],
            "calibration_null_pool_size": [2, 2, 4, 4],
            "empirical_p": [1.0 / 3.0, 0.8, 0.2, 0.9],
            "empirical_q": [0.5, 0.9, 0.4, 0.9],
            "wald_p": [1e-8, 0.5, 1e-6, 0.7],
            "z_score": [6.0, 0.2, 5.0, 0.1],
            "testable": [True, True, True, True],
        }
    ).to_csv(pilot, index=False)
    adaptive_dir = tmp_path / "adaptive"

    tools.main(
        [
            "plan-adaptive-nulls",
            "--results",
            str(pilot),
            "--task-manifest",
            str(manifest_path),
            "--task-output-dir",
            str(adaptive_dir),
            "--target-fdr",
            "0.05",
            "--target-resolved-hits",
            "1",
            "--max-null-pool-size",
            "20",
            "--safety-margin",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert "Wrote adaptive pool plan" in out
    adaptive_manifest = json.loads((adaptive_dir / "manifest.json").read_text())
    pool_plan = json.loads((adaptive_dir / "pool_plan.json").read_text())
    target_df = pd.read_csv(adaptive_dir / "adaptive_pool_targets.csv")
    adaptive_tasks = pd.read_parquet(adaptive_dir / "tasks.parquet")

    assert adaptive_manifest["compatibility_hash"] == manifest["compatibility_hash"]
    assert (
        adaptive_manifest["calibrate_args"]["seed"]
        == manifest["calibrate_args"]["seed"]
    )
    assert pool_plan["rank_column"] == "wald_p"
    assert pool_plan["null_seed_offset"] == 1_000_003
    assert set(pool_plan["pools"]).issubset(set(adaptive_tasks["_pool_key"]))
    assert target_df["additional_perms"].ge(1).all()
    assert (
        adaptive_tasks["perm_index"].max()
        < adaptive_manifest["calibrate_args"]["solver_null_perms"]
    )

    tools.main(
        [
            "apply-null",
            "--task-manifest",
            str(adaptive_dir / "manifest.json"),
            "--null-input",
            str(task_dir / "chunks" / "*.parquet"),
            "--null-input",
            str(adaptive_dir / "chunks" / "*.parquet"),
            "--dry-run",
        ]
    )
    assert "inputs=" in capsys.readouterr().out


@settings(max_examples=100, deadline=None)
@given(
    target_fdr=st.floats(min_value=1e-6, max_value=0.5, allow_nan=False),
    n_testable=st.integers(min_value=1, max_value=1_000_000),
    rank=st.integers(min_value=1, max_value=1_000_000),
    cap=st.integers(min_value=1, max_value=100_000),
    safety=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_adaptive_target_pool_size_hypothesis_properties(
    target_fdr: float,
    n_testable: int,
    rank: int,
    cap: int,
    safety: float,
) -> None:
    rank = min(rank, n_testable)
    target = _adaptive_target_pool_size(
        target_fdr=target_fdr,
        rank=rank,
        n_testable=n_testable,
        max_null_pool_size=cap,
        safety_margin=safety,
    )
    no_safety = _adaptive_target_pool_size(
        target_fdr=target_fdr,
        rank=rank,
        n_testable=n_testable,
        max_null_pool_size=cap,
        safety_margin=0.0,
    )
    weaker_rank = _adaptive_target_pool_size(
        target_fdr=target_fdr,
        rank=min(rank + 1, n_testable),
        n_testable=n_testable,
        max_null_pool_size=cap,
        safety_margin=safety,
    )

    assert 0 <= target <= cap
    assert target >= no_safety
    assert target >= weaker_rank


def test_task_manifest_accepts_parquet_genome_wide(tmp_path: Path) -> None:
    prep_path, gw_path, count_path, tree_path = _write_tiny_manifest_inputs(tmp_path)
    parquet_gw = gw_path.with_suffix(".parquet")
    pd.read_csv(gw_path).to_parquet(parquet_gw, index=False)
    task_dir = tmp_path / "tasks_parquet_input"

    tools.main(
        [
            "make-tasks",
            "--task-output-dir",
            str(task_dir),
            "--",
            *_tiny_manifest_calibrate_args(
                prep_path, parquet_gw, count_path, tree_path
            ),
        ]
    )

    manifest = json.loads((task_dir / "manifest.json").read_text())
    assert manifest["calibrate_args"]["genome_wide"] == str(parquet_gw)
    assert pd.read_parquet(task_dir / "tasks.parquet")["chunk_index"].nunique() == 2

    manifest_path = task_dir / "manifest.json"
    tools.main(["run-tasks", "--task-manifest", str(manifest_path), "--workers", "1"])
    merged = tmp_path / "merged_parquet_input.parquet"
    tools.main(
        ["merge-null", "--task-manifest", str(manifest_path), "--out", str(merged)]
    )
    assert merged.exists()


def test_predict_null_depth_from_csv_and_manual_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "calibrated.csv"
    pd.DataFrame(
        {
            "test_mode": ["presence_absence", "presence_absence", "copy_number"],
            "calibration_bin": ["presence_bin_0", "presence_bin_0", "global"],
            "empirical_p": [0.005, 0.10, 0.20],
            "empirical_q": [0.486, 0.80, 0.50],
            "calibration_null_pool_size": [200, 200, 1000],
        }
    ).to_csv(results, index=False)
    out = tmp_path / "depth.parquet"

    tools.main(
        [
            "predict-null-depth",
            "--results",
            str(results),
            "--target-q",
            "0.05",
            "0.01",
            "--reps-per-bin",
            "10",
            "--out",
            str(out),
        ]
    )

    depth = pd.read_parquet(out)
    presence = depth[
        (depth["test_mode"] == "presence_absence")
        & (depth["calibration_bin"] == "presence_bin_0")
        & (depth["target_q_floor"] == 0.01)
    ].iloc[0]
    expected_required = int(np.ceil(0.486 * 201.0 / 0.01 - 1.0))
    expected_recommended = int(np.ceil(expected_required * 1.05))
    assert int(presence["required_null_pool_size"]) == expected_required
    assert int(presence["required_perms_at_reps_per_bin"]) == int(
        np.ceil(expected_required / 10)
    )
    assert presence["safety_margin"] == 0.05
    assert int(presence["recommended_null_pool_size"]) == expected_recommended
    assert int(presence["recommended_perms_at_reps_per_bin"]) == int(
        np.ceil(expected_recommended / 10)
    )
    assert not bool(presence["current_meets_target"])
    assert int(presence["additional_null_pool_size"]) == expected_required - 200
    assert (
        int(presence["recommended_additional_null_pool_size"])
        == expected_recommended - 200
    )
    assert presence["projected_q_floor_at_required"] <= 0.01
    assert "Wrote null-depth projection" in capsys.readouterr().out

    tools.main(
        [
            "predict-null-depth",
            "--current-q-floor",
            "0.486",
            "--current-null-pool-size",
            "200",
            "--target-q",
            "0.01",
        ]
    )
    manual = pd.read_csv(io.StringIO(capsys.readouterr().out))
    assert int(manual.loc[0, "required_null_pool_size"]) == expected_required
    assert int(manual.loc[0, "recommended_null_pool_size"]) == expected_recommended


def test_scan_solver_argv_preserves_optional_flags() -> None:
    args = argparse.Namespace(
        prep_npz="prep.npz",
        feature_matrix="features.tsv",
        feature_matrix_sep="\t",
        feature_metadata="metadata.tsv",
        feature_type="pfam",
        feature_matrix_read_chunksize=20000,
        matrix_cache="matrix-cache",
        build_matrix_cache=True,
        matrix_read_batch_size=1000,
        matrix_cache_layout="sparse",
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=0.0,
        auto_rho=True,
        solver_backend="exact_pql",
        max_pql_dim=0,
        screen_batch_size=0,
        pql_iterations=3,
        solver_maxiter=1000,
        firth_policy="auto",
        firth_max_iter=25,
        firth_tol=1e-5,
        pad_length=0,
        chunk_index=0,
        n_chunks=1,
        checkpoint_every=500,
        checkpoint_path="scan.checkpoint.json",
        resume=True,
        out_format="parquet",
        out_csv="scan.parquet",
        out_meta="scan.meta.json",
    )

    argv = tools._scan_solver_argv(args)

    assert argv[:2] == ["--prep-npz", "prep.npz"]
    assert "--feature-metadata" in argv
    assert "--build-matrix-cache" in argv
    assert "--auto-rho" in argv
    assert "--resume" in argv
    assert argv[argv.index("--max-pql-dim") + 1] == "0"
    assert argv[argv.index("--screen-batch-size") + 1] == "0"
    assert argv[argv.index("--matrix-cache-layout") + 1] == "sparse"


def test_task_manifest_auto_rho_hash_matches_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prep_path, gw_path, count_path, tree_path = _write_tiny_manifest_inputs(tmp_path)
    solver_meta = tmp_path / "solver_meta.json"
    solver_meta.write_text(json.dumps({"rho_blend": 0.5}), encoding="utf-8")
    task_dir = tmp_path / "tasks_auto_rho"
    calibrate_args = [
        *_tiny_manifest_calibrate_args(prep_path, gw_path, count_path, tree_path),
        "--solver-meta",
        str(solver_meta),
        "--auto-rho",
    ]

    tools.main(
        [
            "make-tasks",
            "--task-output-dir",
            str(task_dir),
            "--",
            *calibrate_args,
        ]
    )
    manifest_path = task_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["calibrate_args"]["rho_blend"] == 0.5
    assert manifest["settings"]["rho_blend"] == 0.5

    tools.main(["run-tasks", "--task-manifest", str(manifest_path), "--workers", "1"])
    merged = tmp_path / "merged_auto_rho.parquet"
    tools.main(
        ["merge-null", "--task-manifest", str(manifest_path), "--out", str(merged)]
    )
    merged_meta = json.loads(merged.with_suffix(".parquet.json").read_text())
    assert merged_meta["settings_hash"] == manifest["settings_hash"]
    shard = pd.read_parquet(merged)
    assert set(shard["settings_hash"]) == {manifest["settings_hash"]}

    apply_prefix = tmp_path / "applied_auto_rho"
    tools.main(
        [
            "apply-null",
            "--task-manifest",
            str(manifest_path),
            "--null-input",
            str(merged),
            "--out-prefix",
            str(apply_prefix),
        ]
    )
    applied = pd.read_csv(tmp_path / "applied_auto_rho_genome_wide_stats.csv")
    assert set(applied["settings_hash"]) == {applied["settings_hash"].iloc[0]}
    assert "Auto-rho: read rho=0.5000" in capsys.readouterr().out
