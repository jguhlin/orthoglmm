from __future__ import annotations

import argparse
import io
import json
import sys
import types
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from orthoglmm import tools
from orthoglmm.task_manifest import _adaptive_target_pool_size


def _tree_sweep_args(**overrides):
    values = {
        "out_dir": "tree_sweep",
        "overwrite": False,
        "trees": ["species.nwk"],
        "tree_list": None,
        "labels": ["run1"],
        "phenotype_file": "phenotypes.csv",
        "phenotype_column": "trait",
        "covariate_columns": ["mass"],
        "busco_column": "busco",
        "keep_missing": True,
        "bridge_scale": 5.0,
        "bridge_r2_disable": 0.95,
        "pc_k": 5,
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "count_matrix": None,
        "count_matrix_sep": None,
        "ridge_lambda": 0.05,
        "rho_blend": 0.9,
        "neff_threshold": 15.0,
        "pad_length": 128,
        "out_format": "csv",
        "run_calibrate": True,
        "n_null": 200000,
        "top_n": 2000,
        "null_batch_size": 10000,
        "skip_null_parquet": False,
        "null_mode": "pagel",
        "null_mix": None,
        "clade_blocks": 16,
        "clade_noise": 0.1,
        "seed": 0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_node_calibrator_extracts_values_with_explicit_warnings(tmp_path: Path) -> None:
    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps({"node_canary_null": {"zbeta": [0.0, "1.5", "bad", float("inf")]}}),
        encoding="utf-8",
    )
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"node_canary_null": {}}), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")

    with pytest.warns(UserWarning) as warnings:
        values = []
        for path in (valid, missing, invalid):
            values.extend(tools._extract_node_canary_zbeta(path))

    assert values == [0.0, 1.5]
    messages = "\n".join(str(w.message) for w in warnings)
    assert "non-numeric node_canary_null.zbeta[2]" in messages
    assert "non-finite node_canary_null.zbeta[3]" in messages
    assert "missing node_canary_null.zbeta" in messages
    assert "failed to read JSON" in messages


def test_evaluate_null_command_reports_uniform_and_bayes_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary_dir = tmp_path / "null_suite"
    summary_dir.mkdir()
    pd.DataFrame(
        {
            "presence_empirical": [0.01, 0.20, 1.0, -0.1, np.nan],
            "copynumber_empirical": [0.05, 0.50, 0.90, np.inf, 1.2],
            "presence_iso": [0.02, 0.30, 0.70, 1.0, "bad"],
            "presence_bayes": [0.01, 0.2, np.nan, 0.04, 0.9],
            "copynumber_bayes": [0.5, 0.6, 0.7, np.nan, 0.8],
        }
    ).to_csv(summary_dir / "null_suite_summary.csv", index=False)

    tools.cmd_evaluate_null(
        argparse.Namespace(
            summary=summary_dir,
            columns=["presence_empirical", "copynumber_empirical", "missing_col"],
            bins=5,
            alpha=0.05,
        )
    )

    out = capsys.readouterr().out
    assert "Calibration summary" in out
    assert "- presence_empirical: n=3" in out
    assert "- copynumber_empirical: n=3" in out
    assert "- missing_col: [missing column]" in out
    assert "- presence_iso: n=4" in out
    assert "- presence_bayes: n=4, frac" in out
    assert "- copynumber_bayes: n=4, frac" in out

    with pytest.raises(SystemExit, match="Summary CSV not found"):
        tools.cmd_evaluate_null(
            argparse.Namespace(
                summary=tmp_path / "missing.csv",
                columns=["presence_empirical"],
                bins=5,
                alpha=0.05,
            )
        )


def test_tools_main_dispatches_evaluate_null(tmp_path: Path, capsys) -> None:
    summary = tmp_path / "summary.csv"
    pd.DataFrame({"presence_empirical": [0.25, 0.75]}).to_csv(summary, index=False)

    tools.main(
        [
            "evaluate-null",
            "--summary",
            str(summary),
            "--columns",
            "presence_empirical",
            "--bins",
            "2",
        ]
    )

    assert "- presence_empirical: n=2" in capsys.readouterr().out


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


def test_version_command_reports_package(capsys) -> None:
    tools.main(["version"])
    assert "orthoglmm" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        tools.main(["--version"])
    assert exc.value.code == 0
    assert "orthoglmm" in capsys.readouterr().out


def test_tools_main_dispatches_annotate_pfam(tmp_path: Path, capsys) -> None:
    of_root = tmp_path / "Results"
    (of_root / "Orthogroups").mkdir(parents=True)
    (of_root / "Orthogroups" / "Orthogroups.tsv").write_text(
        "Orthogroup\tA\tB\nOG0001\tA_g1\tB_g1\n", encoding="utf-8"
    )
    results = tmp_path / "stats.csv"
    pd.DataFrame({"orthogroup_id": ["OG0001"], "wald_p": [0.01]}).to_csv(
        results, index=False
    )
    domtblout = tmp_path / "pfam.domtblout"
    domtblout.write_text(
        "Kinase PF00001.1 100 A_g1 - 300 1e-20 80.0 0.0 1 1 1e-22 1e-20 80.0 0.0 1 90 10 100 8 105 0.98 desc\n",
        encoding="utf-8",
    )
    dat = tmp_path / "Pfam-A.hmm.dat"
    dat.write_text(
        "#=GF ID Kinase\n#=GF AC PF00001.1\n#=GF DE Protein kinase domain\n//\n",
        encoding="utf-8",
    )

    tools.main(
        [
            "annotate-pfam",
            "--results",
            str(results),
            "--orthofinder",
            str(of_root),
            "--pfam-domtblout",
            str(domtblout),
            "--pfam-hmm-dat",
            str(dat),
            "--out",
            str(tmp_path / "pfam_out"),
        ]
    )

    out = capsys.readouterr().out
    assert "Wrote Pfam feature_summary" in out
    annotated = pd.read_csv(tmp_path / "pfam_out" / "stats.csv")
    assert annotated["top_pfam_ids"].tolist() == ["Kinase"]


def test_doctor_reports_configs_and_optional_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pipeline_config = tmp_path / "run.toml"
    pipeline_config.write_text(
        """
[inputs]
species_list = "species.txt"
cov_matrix = "cov.txt"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA"]

[gene_data]
count_matrix = "counts.tsv"
""",
        encoding="utf-8",
    )
    sequence_config = tmp_path / "sequence.toml"
    sequence_config.write_text(
        """
[inputs]
prep_npz = "prep.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"
orthogroup_sequences_dir = "seqs"

[outputs]
outdir = "sequence"
""",
        encoding="utf-8",
    )
    node_config = tmp_path / "node.toml"
    node_config.write_text(
        """
[inputs]
prep_npz = "prep.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"

[outputs]
outdir = "nodes"
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/bin/{name}")

    tools.cmd_doctor(
        argparse.Namespace(
            pipeline_config=str(pipeline_config),
            sequence_config=str(sequence_config),
            node_config=str(node_config),
            strict=False,
        )
    )

    out = capsys.readouterr().out
    assert "[OK] python module numpy" in out
    assert "[OK] pipeline config" in out
    assert "[OK] sequence config" in out
    assert "[OK] node config" in out

    bad_sequence_config = tmp_path / "bad_sequence.toml"
    bad_sequence_config.write_text("bad_key = true\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        tools.cmd_doctor(
            argparse.Namespace(
                pipeline_config=None,
                sequence_config=str(bad_sequence_config),
                node_config=None,
                strict=False,
            )
        )
    assert exc.value.code == 1


def test_build_node_calibrator_payload_and_command(tmp_path: Path, capsys) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps({"node_canary_null": {"zbeta": [0.0, 1.0]}}))
    second.write_text(json.dumps({"node_canary_null": {"zbeta": [2.0, 3.0]}}))

    payload = tools._build_node_calibrator_payload(
        str(tmp_path / "*.json"),
        created="2026-05-31T00:00:00",
    )

    assert payload["stat"] == "z_beta"
    assert payload["tail"] == "upper"
    assert payload["source"] == str(tmp_path / "*.json")
    assert payload["created"] == "2026-05-31T00:00:00"
    assert payload["n_points"] == 4
    assert payload["node"]["z"] == sorted(payload["node"]["z"])
    assert all(0.0 <= p <= 1.0 for p in payload["node"]["p"])

    out_path = tmp_path / "node_calibrator.json"
    tools.cmd_build_node_calibrator(
        argparse.Namespace(json_glob=str(tmp_path / "*.json"), out=out_path)
    )
    written = json.loads(out_path.read_text())
    assert written["n_points"] == 4
    assert "Wrote node calibrator" in capsys.readouterr().out


def test_build_node_calibrator_payload_rejects_empty_input(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"node_canary_null": {"zbeta": []}}))

    with pytest.warns(UserWarning, match="empty node_canary_null.zbeta"):
        with pytest.raises(SystemExit, match="No finite zbeta values"):
            tools._build_node_calibrator_payload(str(tmp_path / "*.json"))


def test_mapping_genus_and_tree_helper_edges(tmp_path: Path) -> None:
    assert tools._parse_cols(None) is None
    assert tools._parse_cols("left,right") == ("left", "right")
    with pytest.raises(SystemExit, match="Expected two"):
        tools._parse_cols("only_one")

    mapping = tmp_path / "mapping.csv"
    mapping.write_text("alias,canonical\nA_old,A\nb_old,B\n", encoding="utf-8")
    loaded, cols = tools._load_mapping(
        mapping,
        cols=None,
        casefold=True,
        left_candidates=("alias",),
        right_candidates=("canonical",),
    )
    assert cols == ("alias", "canonical")
    assert loaded == {"a_old": "A", "b_old": "B"}
    assert tools._apply_name_map("A_OLD", loaded, casefold=True) == "A"
    assert tools._apply_name_map("C", loaded, casefold=True) == "C"

    conflict = tmp_path / "conflict.csv"
    conflict.write_text("alias,canonical\nA_old,A\nA_old,X\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="conflicting mapping"):
        tools._load_mapping(
            conflict,
            cols=("alias", "canonical"),
            casefold=False,
            left_candidates=("alias",),
            right_candidates=("canonical",),
        )

    assert tools._infer_genus("Canis_lupus", None, ["_"], casefold=False) == "Canis"
    assert tools._infer_genus("Canis lupus", None, ["_"], casefold=False) == "Canis"
    assert (
        tools._infer_genus(
            "CANIS_LUPUS", {"canis_lupus": "Canis"}, ["_"], casefold=True
        )
        == "Canis"
    )

    tree = dendropy.Tree.get(data="(A:1,B:1);", schema="newick")
    assert tools._tree_leaf_labels(tree) == ["A", "B"]
    tools._ensure_unique_tree_labels(["A", "B"], "dupes")
    with pytest.raises(SystemExit, match="dupes"):
        tools._ensure_unique_tree_labels(["A", "A"], "dupes")


def test_cmd_prep_tree_aliases_prunes_grafts_and_reports_json(
    tmp_path: Path, capsys
) -> None:
    species_list = tmp_path / "species.txt"
    species_list.write_text(
        "\n".join(
            [
                "Canis_lupus",
                "Canis_latrans",
                "Felis_catus",
                "Felis_silvestris",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tree_path = tmp_path / "input.nwk"
    tree_path.write_text(
        "(Canis_lupus_old:1,Canis_latrans:1,Felis_catus:1,Extra_species:1);",
        encoding="utf-8",
    )
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text(
        "alias,canonical\nCanis_lupus_old,Canis_lupus\n",
        encoding="utf-8",
    )
    out_tree = tmp_path / "prepared.nwk"
    out_species = tmp_path / "prepared_species.txt"
    report = tmp_path / "prepared_report.json"

    tools.cmd_prep_tree(
        argparse.Namespace(
            species_list=str(species_list),
            tree=str(tree_path),
            out_tree=str(out_tree),
            out_species_list=str(out_species),
            alias_map=str(alias_map),
            alias_cols=None,
            alias_casefold=False,
            genus_map=None,
            genus_cols=None,
            genus_casefold=False,
            genus_sep="_",
            prune_extras=True,
            graft_missing=True,
            graft_branch_length=0.25,
            donor_policy="first",
            species_order="input",
            report=str(report),
            require_complete=True,
        )
    )

    assert out_species.read_text(encoding="utf-8").splitlines() == [
        "Canis_lupus",
        "Canis_latrans",
        "Felis_catus",
        "Felis_silvestris",
    ]
    prepared_tree = dendropy.Tree.get(
        path=str(out_tree), schema="newick", preserve_underscores=True
    )
    assert tools._tree_leaf_labels(prepared_tree) == [
        "Canis_lupus",
        "Canis_latrans",
        "Felis_catus",
        "Felis_silvestris",
    ]

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["summary"] == {
        "n_species_input": 4,
        "n_species_output": 4,
        "n_pruned": 1,
        "n_grafted": 1,
        "n_dropped": 0,
    }
    assert [row["canonical_name"] for row in payload["pruned_tips"]] == [
        "Extra_species"
    ]
    species_actions = {
        row["canonical_name"]: row["action"] for row in payload["species"]
    }
    assert species_actions["Felis_silvestris"] == "grafted"
    assert "Wrote tree" in capsys.readouterr().out


def test_cmd_prep_tree_validates_empty_and_duplicate_species(
    tmp_path: Path,
) -> None:
    empty_species = tmp_path / "empty.txt"
    empty_species.write_text("\n", encoding="utf-8")
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text("alias,canonical\nA_old,A\n", encoding="utf-8")
    base_args = {
        "species_list": str(empty_species),
        "tree": str(tmp_path / "unused.nwk"),
        "out_tree": str(tmp_path / "out.nwk"),
        "out_species_list": str(tmp_path / "species_out.txt"),
        "alias_map": str(alias_map),
        "alias_cols": None,
        "alias_casefold": False,
        "genus_map": None,
        "genus_cols": None,
        "genus_casefold": False,
        "genus_sep": "_",
        "prune_extras": True,
        "graft_missing": False,
        "graft_branch_length": None,
        "donor_policy": "first",
        "species_order": "input",
        "report": None,
        "require_complete": False,
    }

    with pytest.raises(SystemExit, match="Species list is empty"):
        tools.cmd_prep_tree(argparse.Namespace(**base_args))

    duplicate_species = tmp_path / "duplicate.txt"
    duplicate_species.write_text("A_old\nA\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicates after aliasing"):
        tools.cmd_prep_tree(
            argparse.Namespace(**{**base_args, "species_list": str(duplicate_species)})
        )


def test_cmd_tree_batch_rename_renames_prunes_reports_and_protects_outputs(
    tmp_path: Path, capsys
) -> None:
    trees_dir = tmp_path / "trees"
    trees_dir.mkdir()
    first_tree = trees_dir / "first.nwk"
    first_tree.write_text("(A_old:1,B_old:1,C:1);", encoding="utf-8")
    second_tree = trees_dir / "second.nwk"
    second_tree.write_text("(A_old:1,C:1);", encoding="utf-8")
    alias_map = tmp_path / "aliases.csv"
    alias_map.write_text("alias,canonical\nA_old,A\nB_old,B\n", encoding="utf-8")
    species_list = tmp_path / "keep.txt"
    species_list.write_text("A\nB\n", encoding="utf-8")
    out_dir = tmp_path / "renamed"
    report = tmp_path / "batch_report.csv"

    args = argparse.Namespace(
        alias_map=str(alias_map),
        alias_cols=None,
        alias_casefold=False,
        species_list=str(species_list),
        out_dir=str(out_dir),
        tree_glob=str(trees_dir / "*.nwk"),
        tree_list=None,
        suffix=".clean",
        overwrite=False,
        report=str(report),
    )
    tools.cmd_tree_batch_rename(args)

    first_out = out_dir / "first.clean.nwk"
    second_out = out_dir / "second.clean.nwk"
    assert first_out.exists()
    assert second_out.exists()
    first_labels = tools._tree_leaf_labels(
        dendropy.Tree.get(
            path=str(first_out), schema="newick", preserve_underscores=True
        )
    )
    second_labels = tools._tree_leaf_labels(
        dendropy.Tree.get(
            path=str(second_out), schema="newick", preserve_underscores=True
        )
    )
    assert first_labels == ["A", "B"]
    assert second_labels == ["A"]

    rows = pd.read_csv(report).sort_values("tree").reset_index(drop=True)
    assert rows["n_renamed"].tolist() == [2, 1]
    assert rows["n_pruned"].tolist() == [1, 1]
    assert rows["n_tips_after"].tolist() == [2, 1]
    assert "Wrote report" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="exists; use --overwrite"):
        tools.cmd_tree_batch_rename(args)


def test_tree_and_sweep_table_helper_edges(tmp_path: Path) -> None:
    t1 = tmp_path / "a.tre"
    t2 = tmp_path / "b.tre"
    t1.write_text("(A:1);", encoding="utf-8")
    t2.write_text("(B:1);", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{t2}\n{t1}\n", encoding="utf-8")

    assert tools._iter_tree_paths(None, str(tree_list)) == [t1, t2]
    assert tools._iter_tree_paths(str(tmp_path / "*.tre"), None) == [t1, t2]
    with pytest.raises(SystemExit, match="Provide --tree-glob"):
        tools._iter_tree_paths(None, None)
    with pytest.raises(SystemExit, match="No trees found"):
        tools._iter_tree_paths(str(tmp_path / "missing*.tre"), None)

    args = argparse.Namespace(
        tree_list=str(tree_list), trees=None, labels=["one", "two"]
    )
    assert tools._iter_tree_inputs(args) == [(str(t2), "one"), (str(t1), "two")]
    with pytest.raises(SystemExit, match="labels length"):
        tools._iter_tree_inputs(
            argparse.Namespace(tree_list=str(tree_list), trees=None, labels=["one"])
        )

    sweep = tmp_path / "sweep.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "test_mode": ["presence_absence", "copy_number", "presence_absence"],
            "z_score": [2.0, 1.0, np.nan],
        }
    ).to_csv(sweep, index=False)
    loaded = tools._load_sweep_table(
        sweep,
        id_col="orthogroup_id",
        test_col="test_mode",
        test_value="presence_absence",
        z_col=None,
    )
    assert loaded["orthogroup_id"].tolist() == ["OG1"]
    assert loaded["z"].tolist() == [2.0]
    with pytest.raises(SystemExit, match="missing id column"):
        tools._load_sweep_table(
            sweep, id_col="missing", test_col=None, test_value=None, z_col=None
        )

    assert np.isnan(tools._top_k_overlap(pd.Series([1.0]), pd.Series([1.0]), 0))
    assert tools._top_k_overlap(
        pd.Series([3.0, 1.0], index=["A", "B"]),
        pd.Series([2.0, 4.0], index=["A", "C"]),
        1,
    ) in {
        0.0,
        1.0,
    }


def test_tree_sweep_run_argument_builders(tmp_path: Path) -> None:
    args = _tree_sweep_args()
    run_dir = tmp_path / "run1"
    paths = tools._tree_sweep_paths(run_dir)

    assert paths == {
        "covariance": run_dir / "covariance_matrix.txt",
        "species": run_dir / "species_names.txt",
        "prep_prefix": run_dir / "prep",
        "stats": run_dir / "genome_wide_stats.csv",
        "meta": run_dir / "genome_wide_meta.json",
        "calibrated_prefix": run_dir / "calibrated",
    }

    prep_args = tools._tree_sweep_prep_args(
        args,
        species_path=paths["species"],
        cov_path=paths["covariance"],
        prep_prefix=paths["prep_prefix"],
    )
    assert prep_args.species_list == str(paths["species"])
    assert prep_args.cov_matrix == str(paths["covariance"])
    assert prep_args.phenotype_file == "phenotypes.csv"
    assert prep_args.covariate_columns == ["mass"]
    assert prep_args.out_prefix == str(paths["prep_prefix"])

    solver_args = tools._tree_sweep_solver_args(
        args,
        prep_prefix=paths["prep_prefix"],
        stats_csv=paths["stats"],
        meta_json=paths["meta"],
    )
    assert solver_args.prep_npz == str(paths["prep_prefix"]) + ".npz"
    assert solver_args.gene_tree_glob == "*.nwk"
    assert solver_args.ridge_lambda == 0.05
    assert solver_args.out_csv == str(paths["stats"])
    assert solver_args.out_meta == str(paths["meta"])

    cal_args = tools._tree_sweep_calibration_args(
        args,
        prep_prefix=paths["prep_prefix"],
        stats_csv=paths["stats"],
        tree_path="species.nwk",
        calibrated_prefix=paths["calibrated_prefix"],
    )
    assert cal_args.genome_wide == str(paths["stats"])
    assert cal_args.prep_npz == str(paths["prep_prefix"]) + ".npz"
    assert cal_args.species_tree == "species.nwk"
    assert cal_args.out_prefix == str(paths["calibrated_prefix"])


def test_tree_sweep_run_validation_and_module_loader(tmp_path: Path) -> None:
    tools._validate_tree_sweep_run_args(_tree_sweep_args(run_calibrate=True))
    with pytest.raises(SystemExit, match="Calibration requires CSV output"):
        tools._validate_tree_sweep_run_args(
            _tree_sweep_args(run_calibrate=True, out_format="parquet")
        )

    module_path = tmp_path / "tiny_module.py"
    module_path.write_text("VALUE = 42\n", encoding="utf-8")
    mod = tools._load_script_module("tiny_module_for_test", module_path)
    assert mod.VALUE == 42


def test_residualization_helpers_cover_ols_sma_and_validation() -> None:
    df = pd.DataFrame(
        {
            "trait": [1.0, 2.0, 4.0, np.nan],
            "size": [1.0, 2.0, 3.0, 4.0],
            "mass": [2.0, 1.0, 0.0, 5.0],
        }
    )
    sub, y, X = tools._prepare_residualization_inputs(
        df,
        trait_column="trait",
        covariate_columns=["size", "mass"],
        log10_trait=False,
        log10_covariates=False,
    )
    assert sub.index.tolist() == [0, 1, 2]
    assert y.tolist() == [1.0, 2.0, 4.0]
    assert X.shape == (3, 2)

    ols_resid = tools._residualize_vectors(y, X, "ols")
    design = np.column_stack([np.ones(len(y)), X])
    np.testing.assert_allclose(
        design.T @ ols_resid, np.zeros(design.shape[1]), atol=1e-12
    )

    sma_x = np.array([[1.0], [2.0], [3.0], [4.0]])
    sma_y = np.array([2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(
        tools._residualize_vectors(sma_y, sma_x, "sma"), 0.0, atol=1e-12
    )

    _, log_y, log_X = tools._prepare_residualization_inputs(
        pd.DataFrame({"trait": [10.0, 100.0], "size": [1.0, 10.0]}),
        trait_column="trait",
        covariate_columns=["size"],
        log10_trait=True,
        log10_covariates=True,
    )
    np.testing.assert_allclose(log_y, [1.0, 2.0])
    np.testing.assert_allclose(log_X[:, 0], [0.0, 1.0])

    with pytest.raises(SystemExit, match="Missing columns"):
        tools._prepare_residualization_inputs(
            df,
            trait_column="missing",
            covariate_columns=["size"],
            log10_trait=False,
            log10_covariates=False,
        )
    with pytest.raises(SystemExit, match="non-positive"):
        tools._prepare_residualization_inputs(
            pd.DataFrame({"trait": [0.0], "size": [1.0]}),
            trait_column="trait",
            covariate_columns=["size"],
            log10_trait=True,
            log10_covariates=False,
        )
    with pytest.raises(SystemExit, match="SMA requires exactly one"):
        tools._residualize_vectors(y, X, "sma")
    with pytest.raises(SystemExit, match="zero variance"):
        tools._residualize_vectors(
            np.array([1.0, 1.0, 1.0]), np.array([[1.0], [2.0], [3.0]]), "sma"
        )


def _node_scan_args(**overrides):
    values = {
        "min_clade_size": 3,
        "min_out_size": 10,
        "min_total_positives": 2,
        "node_prefilter_topk": 100,
        "node_prefilter_min_abs_score": 0.25,
        "node_screen_backend": "jax-ridge",
        "node_screen_topk": 50,
        "node_screen_ridge_lambda": 0.01,
        "node_screen_irls_steps": 4,
        "node_screen_pad_nodes": 128,
        "node_prune_similarity": 0.95,
        "node_null_perms": 99,
        "clade_blocks": 4,
        "ridge_lambda": 1e-4,
        "focal_ridge_lambda": 1e-4,
        "neff_threshold": 20.0,
        "rho_blend": 0.75,
        "pad_length": 128,
        "node_solver_backend": "auto",
        "node_use_firth": True,
        "node_pql_iterations": 3,
        "node_solver_maxiter": 1000,
        "node_max_pql_dim": 512,
        "seed": 123,
        "run_stepwise": True,
        "stepwise_alpha": 0.01,
        "max_origins": 3,
        "node_null_task": "full",
        "observed_summary": None,
        "node_null_input": None,
        "prep_npz": "prep.npz",
        "species_tree": "species.nwk",
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "out_prefix": "out",
        "workers": 2,
        "worker_threads": 1,
        "node_null_shard_index": 0,
        "node_null_n_shards": 1,
        "config": None,
        "write_config_template": None,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_node_scan_config_validation_and_routing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    args = _node_scan_args()
    config = tools._node_scan_config_from_args(args)
    assert config.min_clade_size == 3
    assert config.node_screen_backend == "jax-ridge"
    assert config.node_solver_backend == "auto"
    assert config.node_use_firth is True
    assert config.run_stepwise is True

    tools._validate_node_scan_args(args)
    tools._validate_node_scan_args(
        _node_scan_args(
            node_null_task="apply",
            prep_npz=None,
            species_tree=None,
            gene_tree_glob=None,
            observed_summary="observed.csv",
            node_null_input=["null.csv"],
        )
    )
    with pytest.raises(SystemExit, match="apply requires"):
        tools._validate_node_scan_args(_node_scan_args(node_null_task="apply"))
    with pytest.raises(SystemExit, match="fit requires"):
        tools._validate_node_scan_args(
            _node_scan_args(
                node_null_task="fit", gene_tree_glob=None, gene_tree_list=None
            )
        )

    calls = []

    def fake_apply(**kwargs):
        calls.append(("apply", kwargs))
        return {"summary": "apply.csv"}

    def fake_fit(**kwargs):
        calls.append(("fit", kwargs))
        return {"null": "fit.csv"}

    def fake_fit_nulls(**kwargs):
        calls.append(("fit-nulls", kwargs))
        return {"null": "fit-nulls.csv"}

    def fake_full(**kwargs):
        calls.append(("full", kwargs))
        return {"summary": "full.csv"}

    monkeypatch.setattr(tools, "run_node_scan_apply_shards", fake_apply, raising=False)
    monkeypatch.setattr(tools, "run_node_scan_fit_shard", fake_fit, raising=False)
    monkeypatch.setattr(tools, "run_node_scan", fake_full, raising=False)

    # Patch the imported functions by intercepting the helper's module globals after import.
    import orthoglmm.node_scan as node_scan

    monkeypatch.setattr(node_scan, "run_node_scan_apply_shards", fake_apply)
    monkeypatch.setattr(node_scan, "run_node_scan_fit_shard", fake_fit)
    monkeypatch.setattr(node_scan, "run_node_scan_null_shard", fake_fit_nulls)
    monkeypatch.setattr(node_scan, "run_node_scan", fake_full)

    assert tools._run_node_scan_for_task(
        _node_scan_args(
            node_null_task="apply",
            observed_summary="obs.csv",
            node_null_input=["n.csv"],
        ),
        config,
    ) == {"summary": "apply.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="fit"), config
    ) == {"null": "fit.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="fit-nulls"), config
    ) == {"null": "fit-nulls.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="full"), config
    ) == {"summary": "full.csv"}
    assert [name for name, _ in calls] == ["apply", "fit", "fit-nulls", "full"]

    calls.clear()
    of_root = tmp_path / "Results_Test"
    (of_root / "Resolved_Gene_Trees").mkdir(parents=True)
    (of_root / "Resolved_Gene_Trees" / "OG0001_tree.txt").write_text(
        "(A_a|g1:1,B_b|g2:1);", encoding="utf-8"
    )
    config_path = of_root / "node_scan.toml"
    config_path.write_text(
        f"""
[inputs]
prep_npz = "prep_from_config.npz"
orthofinder_results = "{of_root}"
species_tree = "species.nwk"

[outputs]
outdir = "{of_root / "node_out"}"

[scan]
node_null_task = "fit-nulls"
node_null_perms = 80
run_stepwise = false

[performance]
workers = 3
worker_threads = 1
node_screen_topk = 12
node_solver_backend = "ridge"
node_use_firth = false
node_pql_iterations = 2
node_solver_maxiter = 200
node_max_pql_dim = 128
""",
        encoding="utf-8",
    )
    tools.cmd_node_scan(
        _node_scan_args(
            prep_npz=None,
            gene_tree_glob=None,
            species_tree=None,
            out_prefix=None,
            config=str(config_path),
            run_stepwise=None,
            node_null_task=None,
            node_null_perms=None,
            workers=None,
            worker_threads=None,
            node_screen_topk=None,
            node_solver_backend=None,
            node_use_firth=None,
            node_pql_iterations=None,
            node_solver_maxiter=None,
            node_max_pql_dim=None,
        )
    )
    assert calls[-1][0] == "fit-nulls"
    assert calls[-1][1]["prep_npz"] == "prep_from_config.npz"
    assert calls[-1][1]["gene_tree_glob"].endswith("Resolved_Gene_Trees/OG*_tree.txt")
    assert calls[-1][1]["out_prefix"].endswith("node_out/node_null_0")
    assert calls[-1][1]["workers"] == 3
    assert calls[-1][1]["config"].node_screen_topk == 12
    assert calls[-1][1]["config"].node_solver_backend == "ridge"
    assert calls[-1][1]["config"].node_use_firth is False
    assert calls[-1][1]["config"].node_pql_iterations == 2
    assert calls[-1][1]["config"].node_solver_maxiter == 200
    assert calls[-1][1]["config"].node_max_pql_dim == 128
    assert calls[-1][1]["config"].run_stepwise is False

    calls.clear()
    tools.cmd_node_scan(
        _node_scan_args(
            prep_npz=None,
            gene_tree_glob=None,
            species_tree=None,
            out_prefix=None,
            config=str(config_path),
            dry_run=True,
            run_stepwise=None,
            node_null_task=None,
            node_null_perms=None,
            workers=None,
            worker_threads=None,
            node_screen_topk=None,
            node_solver_backend=None,
            node_use_firth=None,
            node_pql_iterations=None,
            node_solver_maxiter=None,
            node_max_pql_dim=None,
        )
    )
    assert calls == []

    template_path = of_root / "node_template.toml"
    with pytest.raises(SystemExit) as exc:
        tools.cmd_node_scan(
            _node_scan_args(
                prep_npz=None,
                gene_tree_glob=None,
                species_tree=None,
                out_prefix=None,
                write_config_template=str(template_path),
            )
        )
    assert exc.value.code == 0
    assert 'node_null_task = "full"' in template_path.read_text(encoding="utf-8")


def _sequence_triage_args(**overrides):
    values = {
        "prep_npz": "prep.npz",
        "out_csv": "sequence.csv",
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "species_tree": "species.nwk",
        "orthogroup_sequences_dir": "seqs",
        "targets_csv": "targets.csv",
        "stem_clades_csv": "stems.csv",
        "count_matrix": "counts.tsv",
        "count_matrix_sep": "\t",
        "min_prevalence": 0.8,
        "length_sd_frac": 0.15,
        "rer_epsilon": 1e-6,
        "relaxed_max_copy": 2,
        "relaxed_max_multicopy_species": 1,
        "relaxed_max_multicopy_fraction": 0.05,
        "disable_count_copy_prefilter": True,
        "strict_single_copy": False,
        "stem_min_clade_size": 3,
        "stem_min_out_size": 10,
        "stem_min_positive_count": 2,
        "stem_min_positive_fraction": 0.5,
        "stem_null_perms": 99,
        "stem_seed": 7,
        "prime_fdr_alpha": 0.05,
        "weak_fdr_alpha": 0.1,
        "config": None,
        "write_config_template": None,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_trait_evolution_and_sequence_triage_argument_plumbing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trait_args = argparse.Namespace(
        tree="tree.nwk",
        phenotype_csv="traits.csv",
        species_column="Species",
        trait_column="Trait",
        out_csv="out.csv",
        out_json="out.json",
        rscript="/usr/bin/Rscript",
    )
    script = Path("diagnostics.R")
    assert tools._trait_evolution_command(
        trait_args, rscript=trait_args.rscript, script_path=script
    ) == [
        "/usr/bin/Rscript",
        "diagnostics.R",
        "--tree",
        "tree.nwk",
        "--phenotype-csv",
        "traits.csv",
        "--species-column",
        "Species",
        "--trait-column",
        "Trait",
        "--out-csv",
        "out.csv",
        "--out-json",
        "out.json",
    ]
    trait_args.out_json = None
    assert "--out-json" not in tools._trait_evolution_command(
        trait_args, rscript=trait_args.rscript, script_path=script
    )

    seq_args = _sequence_triage_args()
    kwargs = tools._sequence_triage_kwargs(seq_args)
    assert set(kwargs) == set(tools._SEQUENCE_TRIAGE_ARG_NAMES)
    assert kwargs["prep_npz"] == "prep.npz"
    assert kwargs["disable_count_copy_prefilter"] is True

    import orthoglmm.sequence_triage as sequence_triage

    calls = []

    def fake_run_sequence_triage(**run_kwargs):
        calls.append(run_kwargs)
        return {"targets": "sequence.csv", "summary": "summary.json"}

    monkeypatch.setattr(
        sequence_triage, "run_sequence_triage", fake_run_sequence_triage
    )
    tools.cmd_flag_sequence_targets(seq_args)

    assert calls == [kwargs]
    out = capsys.readouterr().out
    assert "Wrote sequence triage targets to sequence.csv" in out
    assert "Wrote sequence triage summary to summary.json" in out

    calls.clear()
    strict_args = _sequence_triage_args(
        strict_single_copy=True,
        relaxed_max_copy=2,
        relaxed_max_multicopy_species=2,
        relaxed_max_multicopy_fraction=0.25,
        disable_count_copy_prefilter=True,
    )
    tools.cmd_flag_sequence_targets(strict_args)
    strict_kwargs = tools._sequence_triage_kwargs(strict_args)
    assert calls == [strict_kwargs]
    assert strict_kwargs["relaxed_max_copy"] == 1
    assert strict_kwargs["relaxed_max_multicopy_species"] == 0
    assert strict_kwargs["relaxed_max_multicopy_fraction"] == 0.0
    assert strict_kwargs["disable_count_copy_prefilter"] is False

    calls.clear()
    config_path = tmp_path / "sequence_followup.toml"
    config_path.write_text(
        """
[inputs]
prep_npz = "prep_from_config.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"
orthogroup_sequences_dir = "seqs"

[outputs]
out_csv = "audit.csv"

[orthology]
strict_single_copy = true
relaxed_max_copy = 2
relaxed_max_multicopy_species = 2
disable_count_copy_prefilter = true
""",
        encoding="utf-8",
    )
    config_args = _sequence_triage_args(
        prep_npz=None,
        out_csv=None,
        gene_tree_glob=None,
        species_tree=None,
        orthogroup_sequences_dir=None,
        relaxed_max_copy=None,
        relaxed_max_multicopy_species=None,
        relaxed_max_multicopy_fraction=None,
        disable_count_copy_prefilter=None,
        config=str(config_path),
    )
    tools.cmd_flag_sequence_targets(config_args)
    assert calls[0]["prep_npz"] == "prep_from_config.npz"
    assert calls[0]["gene_tree_glob"] == "trees/*.txt"
    assert calls[0]["out_csv"] == "audit.csv"
    assert calls[0]["relaxed_max_copy"] == 1
    assert calls[0]["relaxed_max_multicopy_species"] == 0
    assert calls[0]["disable_count_copy_prefilter"] is False

    calls.clear()
    of_root = tmp_path / "Results_Test"
    (of_root / "Resolved_Gene_Trees").mkdir(parents=True)
    (of_root / "Orthogroup_Sequences").mkdir()
    (of_root / "Resolved_Gene_Trees" / "OG0001_tree.txt").write_text(
        "(A_a|g1:1,B_b|g2:1);", encoding="utf-8"
    )
    discovery_config = tmp_path / "sequence_discovery.toml"
    discovery_config.write_text(
        f"""
[inputs]
prep_npz = "prep_from_config.npz"
orthofinder_results = "{of_root}"
species_tree = "species.nwk"

[outputs]
outdir = "{tmp_path / "sequence_out"}"
""",
        encoding="utf-8",
    )
    tools.cmd_flag_sequence_targets(
        _sequence_triage_args(
            prep_npz=None,
            out_csv=None,
            gene_tree_glob=None,
            species_tree=None,
            orthogroup_sequences_dir=None,
            targets_csv=None,
            stem_clades_csv=None,
            config=str(discovery_config),
        )
    )
    assert calls[0]["gene_tree_glob"].endswith("Resolved_Gene_Trees/OG*_tree.txt")
    assert calls[0]["orthogroup_sequences_dir"].endswith("Orthogroup_Sequences")
    assert calls[0]["out_csv"].endswith("sequence_out/sequence_triage_audit.csv")
    assert calls[0]["targets_csv"].endswith("sequence_out/sequence_triage_targets.csv")
    assert calls[0]["stem_clades_csv"].endswith(
        "sequence_out/sequence_triage_stem_clades.csv"
    )

    calls.clear()
    dry_run_args = _sequence_triage_args(
        prep_npz=None,
        out_csv=None,
        gene_tree_glob=None,
        species_tree=None,
        orthogroup_sequences_dir=None,
        targets_csv=None,
        stem_clades_csv=None,
        config=str(discovery_config),
        dry_run=True,
    )
    tools.cmd_flag_sequence_targets(dry_run_args)
    assert calls == []
    dry_run_out = capsys.readouterr().out
    assert '"gene_tree_glob"' in dry_run_out
    assert "sequence_triage_targets.csv" in dry_run_out

    template_path = tmp_path / "sequence_template.toml"
    with pytest.raises(SystemExit) as exc:
        tools.cmd_flag_sequence_targets(
            _sequence_triage_args(
                prep_npz=None,
                out_csv=None,
                gene_tree_glob=None,
                species_tree=None,
                orthogroup_sequences_dir=None,
                write_config_template=str(template_path),
            )
        )
    assert exc.value.code == 0
    assert "strict_single_copy = false" in template_path.read_text(encoding="utf-8")

    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="Rscript not found"):
        tools.cmd_trait_evolution(
            argparse.Namespace(**{**trait_args.__dict__, "rscript": None})
        )

    run_calls = []

    def fake_run(cmd, check):
        run_calls.append((cmd, check))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    tools.cmd_trait_evolution(trait_args)

    assert run_calls
    assert run_calls[0][0][:2] == [
        "/usr/bin/Rscript",
        str(
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "trait_evolution_diagnostics.R"
        ),
    ]
    assert run_calls[0][1] is True

    result_json = tmp_path / "OG.json"
    result_json.write_text(json.dumps({"orthogroup_id": "OG1"}), encoding="utf-8")
    fake_summary_module = types.SimpleNamespace(
        summarize=lambda obj, **kwargs: f"{obj['orthogroup_id']} markdown={kwargs['markdown']}"
    )
    monkeypatch.setitem(sys.modules, "summarize_result", fake_summary_module)
    tools.cmd_summarize_og(
        argparse.Namespace(
            json_file=str(result_json),
            alpha=0.05,
            emp_alpha=0.1,
            markdown=True,
            metrics_csv=None,
        )
    )

    assert "OG1 markdown=True" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="Failed to read JSON"):
        tools.cmd_summarize_og(
            argparse.Namespace(
                json_file=str(tmp_path / "missing.json"),
                alpha=0.05,
                emp_alpha=0.1,
                markdown=False,
                metrics_csv=None,
            )
        )


def test_tree_batch_rename_residualize_and_sweep_summary(tmp_path: Path) -> None:
    tree1 = tmp_path / "t1.tre"
    tree2 = tmp_path / "t2.tre"
    tree1.write_text("(A_old:0.1,B:0.2);\n", encoding="utf-8")
    tree2.write_text("(A_old:0.3,C:0.4);\n", encoding="utf-8")

    alias_map = tmp_path / "alias.csv"
    alias_map.write_text("alias,canonical\nA_old,A\n", encoding="utf-8")

    out_dir = tmp_path / "renamed"
    report = tmp_path / "rename_report.csv"
    rename_args = argparse.Namespace(
        tree_glob=str(tmp_path / "*.tre"),
        tree_list=None,
        alias_map=str(alias_map),
        alias_cols=None,
        alias_casefold=False,
        species_list=None,
        out_dir=str(out_dir),
        suffix="_renamed",
        overwrite=False,
        report=str(report),
    )
    tools.cmd_tree_batch_rename(rename_args)
    assert (out_dir / "t1_renamed.tre").exists()
    assert (out_dir / "t2_renamed.tre").exists()
    assert report.exists()

    trait_csv = tmp_path / "traits.csv"
    df = pd.DataFrame(
        {
            "Species": ["A", "B", "C"],
            "trait": [1.0, 2.0, 3.0],
            "size": [10.0, 11.0, 13.0],
        }
    )
    df.to_csv(trait_csv, index=False)
    resid_out = tmp_path / "traits_resid.csv"
    resid_args = argparse.Namespace(
        input_csv=str(trait_csv),
        trait_column="trait",
        covariate_columns=["size"],
        method="ols",
        log10_trait=False,
        log10_covariates=False,
        out_csv=str(resid_out),
        out_column="trait_resid",
    )
    tools.cmd_residualize_trait(resid_args)
    out_df = pd.read_csv(resid_out)
    assert "trait_resid" in out_df.columns

    stats1 = tmp_path / "stats1.csv"
    stats2 = tmp_path / "stats2.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [1.2, -0.3],
        }
    ).to_csv(stats1, index=False)
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [1.1, -0.1],
        }
    ).to_csv(stats2, index=False)

    summary_out = tmp_path / "sweep_summary.csv"
    sweep_args = argparse.Namespace(
        stats=[str(stats1), str(stats2)],
        labels=["t1", "t2"],
        id_col="orthogroup_id",
        test_col="test_mode",
        test="presence_absence",
        z_col="z_score",
        top_k=1,
        out=str(summary_out),
    )
    tools.cmd_tree_sweep_summary(sweep_args)
    assert summary_out.exists()
