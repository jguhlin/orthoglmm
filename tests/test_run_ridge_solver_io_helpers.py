from __future__ import annotations

# ruff: noqa: F401
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.run_ridge_solver as ridge_mod
import orthoglmm.solver_runner as solver_runner
from scripts.run_ridge_solver import (
    AsyncProgressLogger,
    build_solver_meta,
    _find_resume_checkpoint,
    _load_resume_rows,
    _maybe_write_checkpoint,
    _resolve_checkpoint_path,
    _solve_count_matrix_rows,
    _solve_for_feature_row,
    _solve_for_predictors,
    _solve_response_pair,
    _solver_covariates_and_weights,
    _solver_pad_target,
    _solver_result_row,
    _use_pc_fallback,
    load_prep_bundle,
    run_count_matrix,
    run_feature_matrix,
    slice_family_chunk,
    solver_input_paths,
    StreamingResultWriter,
    tree_paths_from_args,
    validate_prep_bundle,
    write_checkpoint,
    write_solver_outputs,
)
from orthoglmm.feature_matrix import (
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
)
from orthoglmm.matrix_store import MatrixStore, build_matrix_cache
from orthoglmm.solver_io import (
    AsyncProgressLogger as PackageAsyncProgressLogger,
    StreamingResultWriter as PackageStreamingResultWriter,
    find_resume_checkpoint as package_find_resume_checkpoint,
    load_resume_rows as package_load_resume_rows,
    resolve_checkpoint_path as package_resolve_checkpoint_path,
    write_checkpoint as package_write_checkpoint,
    write_solver_outputs as package_write_solver_outputs,
)
from orthoglmm.solver_cli import build_parser as package_build_parser
from orthoglmm.solver_config import (
    build_solver_meta as package_build_solver_meta,
    solver_backend_kwargs,
    solver_input_paths as package_solver_input_paths,
    tree_paths_from_args as package_tree_paths_from_args,
)
from orthoglmm.solver_output import solver_result_row
from orthoglmm.solver_runner import (
    EXACT_RESPONSE_RESULT_CACHE as package_exact_response_result_cache,
    exact_response_cache_key as package_exact_response_cache_key,
    solve_for_feature_row as package_solve_for_feature_row,
    solve_for_predictors as package_solve_for_predictors,
    solve_response_pair as package_solve_response_pair,
    solver_covariates_and_weights as package_solver_covariates_and_weights,
    solver_pad_target as package_solver_pad_target,
    use_pc_fallback as package_use_pc_fallback,
)


def _write_prep(path: Path, **overrides) -> None:
    payload = {
        "species_list": np.array(["A", "B", "C"], dtype=str),
        "phylo_cov": np.eye(3, dtype=float),
        "phenotype": np.array([1.0, 0.0, 1.0], dtype=float),
        "busco": np.array([], dtype=float),
        "covariates": np.empty((3, 0), dtype=float),
        "pc_covariates": np.empty((3, 0), dtype=float),
        "bridge_weights": np.ones(3, dtype=float),
        "n_eff": np.array([2.5], dtype=float),
    }
    payload.update(overrides)
    np.savez(path, **payload)


def test_load_and_validate_prep_bundle_normalizes_empty_optional_arrays(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    _write_prep(prep_path)

    prep = load_prep_bundle(prep_path)
    validate_prep_bundle(prep)

    assert prep["species_list"] == ["A", "B", "C"]
    assert prep["busco"] is None
    assert prep["covariates"] is None
    assert prep["pc_covariates"] is None
    assert prep["n_eff"] == 2.5


def test_validate_prep_bundle_reports_alignment_errors(tmp_path: Path):
    prep_path = tmp_path / "bad_prep.npz"
    _write_prep(prep_path, phylo_cov=np.eye(2), n_eff=np.array(4.0))
    prep = load_prep_bundle(prep_path)

    with pytest.raises(ValueError, match="Mismatch between phylo_cov shape"):
        validate_prep_bundle(prep)

    prep["phylo_cov"] = np.eye(3)
    prep["phenotype"] = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="Mismatch between phenotype length"):
        validate_prep_bundle(prep)

    with pytest.raises(ValueError, match="missing required keys"):
        validate_prep_bundle({"species_list": ["A"]})


def test_pc_fallback_requires_pcs_and_low_neff():
    assert _use_pc_fallback is package_use_pc_fallback

    prep = {"pc_covariates": np.ones((3, 2)), "n_eff": 4.0}
    assert _use_pc_fallback(prep, neff_threshold=5.0)
    assert not _use_pc_fallback(prep, neff_threshold=3.0)
    assert not _use_pc_fallback({"pc_covariates": None, "n_eff": 1.0}, 5.0)
    assert not _use_pc_fallback({"pc_covariates": np.empty((3, 0)), "n_eff": 1.0}, 5.0)


def test_checkpoint_path_resolution_and_legacy_resume(tmp_path: Path, capsys):
    assert _resolve_checkpoint_path is package_resolve_checkpoint_path
    assert _find_resume_checkpoint is package_find_resume_checkpoint

    args = Namespace(out_csv=str(tmp_path / "stats.csv"), checkpoint_path=None)
    preferred = _resolve_checkpoint_path(args)
    assert preferred == tmp_path / "checkpoints" / "stats.checkpoint.csv"

    explicit = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=str(tmp_path / "custom.csv"),
    )
    assert _resolve_checkpoint_path(explicit) == tmp_path / "custom.csv"

    legacy = tmp_path / "stats.checkpoint.csv"
    legacy.write_text("orthogroup_id,test_mode\nOG1,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == legacy
    assert "legacy sibling checkpoint" in capsys.readouterr().err

    preferred.parent.mkdir()
    preferred.write_text("orthogroup_id,test_mode\nOG2,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == preferred


def test_write_checkpoint_replaces_atomically_and_cleans_temp(tmp_path: Path):
    assert write_checkpoint is package_write_checkpoint

    checkpoint = tmp_path / "nested" / "solver.checkpoint.csv"
    write_checkpoint(
        [
            {"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.2},
            {"orthogroup_id": "OG1", "test_mode": "copy_number", "z_score": -0.4},
        ],
        checkpoint,
    )
    first = pd.read_csv(checkpoint)
    assert first["test_mode"].tolist() == ["presence_absence", "copy_number"]

    write_checkpoint(
        [{"orthogroup_id": "OG2", "test_mode": "copy_number", "z_score": 0.0}],
        checkpoint,
    )
    second = pd.read_csv(checkpoint)
    assert second["orthogroup_id"].tolist() == ["OG2"]
    assert not list(checkpoint.parent.glob(".*.tmp-*"))


def test_async_progress_logger_records_write_errors():
    assert AsyncProgressLogger is PackageAsyncProgressLogger

    def broken_printer(_msg):
        raise RuntimeError("print failed")

    logger = AsyncProgressLogger(printer=broken_printer).start()
    assert logger.put("hello")
    logger.close()

    assert logger.write_errors == ["print failed"]


def test_async_progress_logger_reports_full_queue_without_starting_thread():
    logger = AsyncProgressLogger(maxsize=1)

    assert logger.put("first")
    assert not logger.put("second")


def test_resume_rows_and_checkpoint_due_helpers(tmp_path: Path, capsys):
    assert _load_resume_rows is package_load_resume_rows

    args = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        resume=False,
        checkpoint_every=2,
    )
    checkpoint = _resolve_checkpoint_path(args)
    assert _load_resume_rows(args, checkpoint) == ([], set(), 0)

    write_checkpoint(
        [
            {"orthogroup_id": "OG1", "test_mode": "presence_absence"},
            {"orthogroup_id": "OG1", "test_mode": "copy_number"},
        ],
        checkpoint,
    )
    args.resume = True
    rows, done, written = _load_resume_rows(args, checkpoint)
    assert len(rows) == 2
    assert done == {"OG1"}
    assert written == 2
    assert "Resume: loaded 2 rows" in capsys.readouterr().out

    class Logger:
        def __init__(self):
            self.messages = []

        def put(self, msg):
            self.messages.append(msg)
            return True

    logger = Logger()
    assert (
        _maybe_write_checkpoint(
            rows=rows,
            checkpoint_path=checkpoint,
            checkpoint_every=3,
            checkpoint_written=2,
            progress_logger=logger,
        )
        == 2
    )
    rows.append({"orthogroup_id": "OG2", "test_mode": "presence_absence"})
    rows.append({"orthogroup_id": "OG2", "test_mode": "copy_number"})
    assert (
        _maybe_write_checkpoint(
            rows=rows,
            checkpoint_path=checkpoint,
            checkpoint_every=2,
            checkpoint_written=2,
            progress_logger=logger,
        )
        == 4
    )
    assert pd.read_csv(checkpoint)["orthogroup_id"].tolist() == [
        "OG1",
        "OG1",
        "OG2",
        "OG2",
    ]
    assert logger.messages[-1].startswith("[solver] checkpoint ->")


def test_slice_family_chunk_handles_full_and_empty_chunks():
    family_ids = ["OG1", "OG2", "OG3", "OG4", "OG5"]
    counts = np.arange(10).reshape(5, 2)

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 1, 3)
    assert ids == ["OG3", "OG4"]
    assert start == 2
    assert end == 4
    np.testing.assert_array_equal(chunk, counts[2:4])

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 9, 3)
    assert ids == []
    assert start == 18
    assert end == 5
    assert chunk.shape == (0, 2)

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 0, 1)
    assert ids == family_ids
    assert start == 0
    assert end == len(family_ids)
    np.testing.assert_array_equal(chunk, counts)


def test_tree_paths_from_args_reads_list_and_glob(tmp_path: Path):
    assert tree_paths_from_args is package_tree_paths_from_args

    first = tmp_path / "OG1_tree.txt"
    second = tmp_path / "OG2_tree.txt"
    first.write_text("(A,B);\n", encoding="utf-8")
    second.write_text("(A,C);\n", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    args = Namespace(gene_tree_list=str(tree_list), gene_tree_glob=None)
    assert tree_paths_from_args(args) == [second, first]

    args = Namespace(gene_tree_list=None, gene_tree_glob=str(tmp_path / "*_tree.txt"))
    assert tree_paths_from_args(args) == [first, second]

    args = Namespace(gene_tree_list=None, gene_tree_glob=str(tmp_path / "missing*.txt"))
    with pytest.raises(ValueError, match="No gene tree files"):
        tree_paths_from_args(args)


def test_write_solver_outputs_respects_format_and_creates_parent(tmp_path: Path):
    assert write_solver_outputs is package_write_solver_outputs

    df = pd.DataFrame({"orthogroup_id": ["OG1"], "z_score": [1.2]})
    out_csv = tmp_path / "nested" / "stats.csv"

    written = write_solver_outputs(df, out_csv, "csv")

    assert written == [str(out_csv)]
    assert pd.read_csv(out_csv)["orthogroup_id"].tolist() == ["OG1"]

    parquet_only = tmp_path / "nested" / "stats_only.csv"
    written = write_solver_outputs(df, parquet_only, "parquet")
    assert written == [str(parquet_only.with_suffix(".parquet"))]
    assert pd.read_parquet(parquet_only.with_suffix(".parquet"))[
        "orthogroup_id"
    ].tolist() == ["OG1"]

    parquet_named = tmp_path / "nested" / "already.parquet"
    written = write_solver_outputs(df, parquet_named, "parquet")
    assert written == [str(parquet_named)]

    both_csv = tmp_path / "nested" / "stats_both.csv"
    written = write_solver_outputs(df, both_csv, "both")
    assert written == [str(both_csv), str(both_csv.with_suffix(".parquet"))]
    assert both_csv.exists()
    assert both_csv.with_suffix(".parquet").exists()


def test_build_solver_meta_and_input_paths():
    assert build_solver_meta is package_build_solver_meta
    assert solver_input_paths is package_solver_input_paths

    args = Namespace(
        prep_npz="prep.npz",
        count_matrix="counts.tsv",
        gene_tree_list=None,
        gene_tree_glob=None,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        auto_rho=True,
    )

    meta = build_solver_meta([Path("OG1_tree.txt")], 4, args, rho=0.3)

    assert meta == {
        "gene_trees": 1,
        "families_matrix": 4,
        "ridge_lambda": 0.5,
        "neff_threshold": 12.0,
        "rho_blend": 0.3,
        "auto_rho": True,
        "chunk_index": 0,
        "n_chunks": 1,
    }
    assert solver_input_paths(args) == ["prep.npz", "counts.tsv"]

    args.count_matrix = None
    args.gene_tree_list = "trees.txt"
    assert solver_input_paths(args) == ["prep.npz", "trees.txt"]

    args.gene_tree_list = None
    args.gene_tree_glob = "*_tree.txt"
    assert solver_input_paths(args) == ["prep.npz", "*_tree.txt"]


def test_solver_backend_kwargs_defaults_and_override():
    defaults = Namespace()
    assert solver_backend_kwargs(defaults) == {
        "solver_backend": "auto",
        "max_pql_dim": 512,
        "pql_iterations": 3,
        "solver_maxiter": 1000,
        "firth_policy": "always",
        "firth_max_iter": 25,
        "firth_tol": 1e-5,
    }

    args = Namespace(
        solver_backend="exact_pql",
        max_pql_dim=128,
        pql_iterations=4,
        solver_maxiter=250,
        firth_policy="auto",
        firth_max_iter=30,
        firth_tol=1e-6,
    )
    assert solver_backend_kwargs(args, solver_backend="reverse_score") == {
        "solver_backend": "reverse_score",
        "max_pql_dim": 128,
        "pql_iterations": 4,
        "solver_maxiter": 250,
        "firth_policy": "auto",
        "firth_max_iter": 30,
        "firth_tol": 1e-6,
    }


def test_solver_covariate_weight_and_pad_helpers():
    assert _solver_covariates_and_weights is package_solver_covariates_and_weights
    assert _solver_pad_target is package_solver_pad_target

    base = np.arange(6).reshape(3, 2)
    pcs = np.ones((3, 1))
    weights = np.array([0.1, 0.2, 0.3])
    prep = {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "covariates": base,
        "pc_covariates": pcs,
        "bridge_weights": weights,
    }

    extra, selected_weights = _solver_covariates_and_weights(prep, use_pc=False)
    np.testing.assert_array_equal(extra, base)
    np.testing.assert_array_equal(selected_weights, weights)

    extra, selected_weights = _solver_covariates_and_weights(prep, use_pc=True)
    np.testing.assert_array_equal(extra, np.column_stack([base, pcs]))
    assert selected_weights is None

    extra, selected_weights = _solver_covariates_and_weights(
        prep, use_pc=False, solver_backend="reverse_score"
    )
    np.testing.assert_array_equal(extra, np.column_stack([base, pcs]))
    assert selected_weights is None

    assert _solver_pad_target(prep, pad_length=0) == 3
    assert _solver_pad_target(prep, pad_length=None) == 3
    assert _solver_pad_target(prep, pad_length=8) == 8
