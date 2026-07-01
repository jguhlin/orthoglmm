from __future__ import annotations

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
    }
    assert solver_input_paths(args) == ["prep.npz", "counts.tsv"]

    args.count_matrix = None
    args.gene_tree_list = "trees.txt"
    assert solver_input_paths(args) == ["prep.npz", "trees.txt"]

    args.gene_tree_list = None
    args.gene_tree_glob = "*_tree.txt"
    assert solver_input_paths(args) == ["prep.npz", "*_tree.txt"]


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


def test_solve_response_pair_runs_unweighted_only_without_pc():
    assert _solve_response_pair is package_solve_response_pair

    calls = []

    def fake_solver(x_pheno, y_vec, phylo_cov, **kwargs):
        calls.append(kwargs)
        return {
            "z_beta": 2.0 if kwargs["weights"] is not None else -1.0,
            "method": "fake",
        }

    x_pheno = np.array([1.0, 0.0, 1.0])
    y_vec = np.array([0.0, 1.0, 1.0])
    phylo = np.eye(3)
    weights = np.array([0.2, 0.3, 0.4])

    res_w, res_uw = _solve_response_pair(
        x_pheno=x_pheno,
        y_vec=y_vec,
        phylo_cov=phylo,
        covariates=None,
        weights_used=weights,
        family="bernoulli",
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.1,
        pad_target=8,
        use_pc=False,
        solver_func=fake_solver,
    )

    assert res_w["z_beta"] == 2.0
    assert res_uw["z_beta"] == -1.0
    assert [call["weights"] is not None for call in calls] == [True, False]
    assert {call["pad_to_n"] for call in calls} == {8}

    calls.clear()
    res_w, res_uw = _solve_response_pair(
        x_pheno=x_pheno,
        y_vec=y_vec,
        phylo_cov=phylo,
        covariates=None,
        weights_used=None,
        family="bernoulli",
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.1,
        pad_target=8,
        use_pc=True,
        solver_func=fake_solver,
    )
    assert res_w is res_uw
    assert len(calls) == 1


def test_solve_response_pair_reverse_score_bypasses_robust_solver():
    def forbidden_solver(*_args, **_kwargs):
        raise AssertionError("robust solver should not be called")

    trait = np.array([0.0, 0.0, 1.0, 1.0])
    feature = np.array([0.0, 1.0, 0.0, 1.0])

    res_w, res_uw = _solve_response_pair(
        x_pheno=trait,
        y_vec=feature,
        phylo_cov=np.eye(4),
        covariates=None,
        weights_used=None,
        family="bernoulli",
        ridge_lambda=0.1,
        neff_threshold=12.0,
        rho=0.0,
        pad_target=4,
        use_pc=True,
        solver_backend="reverse_score",
        solver_func=forbidden_solver,
    )

    assert res_w is res_uw
    assert res_w["method"] == "reverse_score"
    assert res_w["feature_family"] == "bernoulli"
    assert np.isfinite(res_w["z_beta"])


def test_solve_response_pair_forwards_exact_solver_options():
    captured = []

    def fake_solver(_x_pheno, _y_vec, _phylo_cov, **kwargs):
        captured.append(kwargs)
        return {"z_beta": 1.0, "method": "fake"}

    _solve_response_pair(
        x_pheno=np.array([0.0, 1.0, 0.0, 1.0]),
        y_vec=np.array([0.0, 1.0, 0.0, 1.0]),
        phylo_cov=np.eye(4),
        covariates=None,
        weights_used=None,
        family="bernoulli",
        ridge_lambda=0.11,
        neff_threshold=12.0,
        rho=0.0,
        pad_target=4,
        use_pc=True,
        solver_backend="exact_pql",
        max_pql_dim=99,
        pql_iterations=2,
        solver_maxiter=123,
        firth_policy="auto",
        firth_max_iter=17,
        firth_tol=2e-4,
        solver_func=fake_solver,
    )

    opts = captured[0]["options"]
    assert captured[0]["solver_backend"] == "exact_pql"
    assert opts.max_pql_dim == 99
    assert opts.pql_iterations == 2
    assert opts.maxiter == 123
    assert opts.firth_policy == "auto"
    assert opts.use_firth is True
    assert opts.firth_max_iter == 17
    assert opts.firth_tol == 2e-4


def test_solve_for_feature_row_reuses_duplicate_exact_response(monkeypatch):
    assert ridge_mod._EXACT_RESPONSE_RESULT_CACHE is package_exact_response_result_cache
    assert _solve_for_feature_row is package_solve_for_feature_row
    assert ridge_mod._exact_response_cache_key is package_exact_response_cache_key

    calls = []

    def fake_solver(_x_pheno, y_vec, _phylo_cov, **kwargs):
        calls.append((tuple(np.asarray(y_vec, dtype=float)), kwargs["family"]))
        return {"z_beta": float(len(calls)), "method": "fake"}

    monkeypatch.setattr(solver_runner, "solve_glmm_robust", fake_solver)
    ridge_mod._EXACT_RESPONSE_RESULT_CACHE.clear()
    prep = {
        "species_list": ["A", "B", "C", "D"],
        "phenotype": np.array([0.0, 1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(4),
        "busco": None,
        "covariates": None,
        "pc_covariates": np.ones((4, 1)),
        "bridge_weights": None,
        "n_eff": 1.0,
    }
    counts = np.array([1.0, 0.0, 1.0, 0.0])

    first = ridge_mod._solve_for_feature_row(
        feature_id="OG1",
        counts_row=counts,
        feature_metadata={"feature_type": "orthogroup"},
        prep=prep,
        ridge_lambda=0.1,
        neff_threshold=99.0,
        rho=0.0,
        pad_length=4,
        predictor_source="matrix",
        solver_backend="exact_pql",
        solver_func=fake_solver,
    )
    second = ridge_mod._solve_for_feature_row(
        feature_id="OG2",
        counts_row=counts.copy(),
        feature_metadata={"feature_type": "orthogroup"},
        prep=prep,
        ridge_lambda=0.1,
        neff_threshold=99.0,
        rho=0.0,
        pad_length=4,
        predictor_source="matrix",
        solver_backend="exact_pql",
        solver_func=fake_solver,
    )

    assert len(calls) == 2
    assert [row["orthogroup_id"] for row in first] == ["OG1", "OG1"]
    assert [row["orthogroup_id"] for row in second] == ["OG2", "OG2"]
    assert [row["z_score"] for row in first] == [1.0, 2.0]
    assert [row["z_score"] for row in second] == [1.0, 2.0]
    ridge_mod._EXACT_RESPONSE_RESULT_CACHE.clear()


def test_solver_result_row_marks_weighted_success():
    assert _solver_result_row is solver_result_row

    row = _solver_result_row(
        orthogroup_id="OG1",
        test_mode="presence_absence",
        predictor_source="matrix",
        use_pc=False,
        weights_used=np.ones(3),
        res_w={
            "method": "weighted",
            "beta": 0.5,
            "se_beta": 0.25,
            "z_beta": 2.0,
            "wald_p": 0.04,
            "converged": True,
            "n_eff": 3.0,
            "rho_used": 0.1,
            "solver_method": "pql",
            "solver_iterations": 4,
            "solver_condition": 10.0,
            "transform": "none",
        },
        res_uw={"z_beta": -0.5},
    )
    assert row["solver_model"] == "weighted"
    assert row["model_family"] == "bernoulli"
    assert row["effect"] == 0.5
    assert row["direction"] == "enriched"
    assert row["convergence_status"] == "converged"
    assert row["testable"] is True
    assert row["solver_failed"] is False
    assert row["convergence_warning"] is False
    assert row["bridge_applied"] is True
    assert row["z_score_weighted"] == 2.0
    assert row["z_score_unweighted"] == -0.5


def test_solver_result_row_marks_failed_rows():
    failed = _solver_result_row(
        orthogroup_id="OG_bad",
        test_mode="presence_absence",
        predictor_source="matrix",
        use_pc=False,
        weights_used=None,
        res_w={
            "beta": float("nan"),
            "z_beta": float("nan"),
            "wald_p": float("nan"),
            "converged": False,
            "n_eff": 1.0,
        },
        res_uw={"z_beta": float("nan")},
        response=np.array([1.0, np.nan, 0.0]),
        phenotype=np.array([1.0, 0.0, 1.0]),
        family="bernoulli",
        neff_threshold=3.0,
    )
    assert failed["direction"] == "unknown"
    assert failed["n_species"] == 3
    assert failed["n_trait_positive"] == 2
    assert failed["n_trait_negative"] == 1
    assert failed["feature_prevalence"] == 0.5
    assert failed["too_rare"] is True
    assert failed["nearly_fixed"] is True
    assert failed["low_effective_sample"] is True
    assert failed["high_missingness"] is True
    assert failed["solver_failed"] is True
    assert failed["convergence_warning"] is True
    assert failed["convergence_status"] == "failed"


def test_solver_result_row_marks_not_testable_rows():
    not_testable = _solver_result_row(
        orthogroup_id="OG_constant",
        test_mode="presence_absence",
        predictor_source="matrix",
        use_pc=False,
        weights_used=None,
        res_w={
            "beta": float("nan"),
            "z_beta": 0.0,
            "wald_p": 1.0,
            "converged": False,
            "testable": False,
            "solver_failed": False,
            "convergence_status": "not_testable",
            "convergence_warning": False,
            "solver_condition": "not_testable_constant_feature",
            "note": "feature is constant after filtering",
        },
        res_uw={"z_beta": 0.0},
        response=np.ones(3),
        phenotype=np.array([1.0, 0.0, 1.0]),
        family="bernoulli",
        neff_threshold=3.0,
    )
    assert not_testable["wald_p"] == 1.0
    assert not_testable["z_score"] == 0.0
    assert not_testable["testable"] is False
    assert not_testable["solver_failed"] is False
    assert not_testable["convergence_warning"] is False
    assert not_testable["convergence_status"] == "not_testable"
    assert not_testable["solver_condition"] == "not_testable_constant_feature"
    assert not_testable["nearly_fixed"] is True


def _fake_predictor_prep() -> dict:
    return {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "busco": np.array([0.9, 0.8, 0.7]),
        "covariates": np.ones((3, 1)),
        "pc_covariates": None,
        "bridge_weights": np.array([0.4, 0.5, 0.6]),
        "n_eff": 3.0,
    }


def _assert_fake_predictor_rows(rows: list[dict]) -> None:
    assert [row["test_mode"] for row in rows] == ["presence_absence", "copy_number"]
    assert [row["model_family"] for row in rows] == ["bernoulli", "poisson"]
    assert [row["direction"] for row in rows] == ["enriched", "enriched"]
    assert [row["n_species"] for row in rows] == [3, 3]
    assert [row["n_trait_positive"] for row in rows] == [2, 2]
    assert [row["n_trait_negative"] for row in rows] == [1, 1]
    assert rows[0]["feature_prevalence"] == pytest.approx(2 / 3)
    assert rows[1]["copy_number_mean"] == pytest.approx(1.0)
    assert rows[0]["nearly_fixed"] is True
    assert rows[0]["low_effective_sample"] is False
    assert [row["solver_method"] for row in rows] == ["bernoulli", "poisson"]
    assert all(row["bridge_applied"] for row in rows)
    assert all(row["z_score_weighted"] == 3.0 for row in rows)
    assert all(row["z_score_unweighted"] == 1.0 for row in rows)


def test_solve_for_predictors_with_fake_solver(monkeypatch):
    assert _solve_for_predictors is package_solve_for_predictors

    assembled = {}

    def fake_assemble(phenotype, *, busco_completeness, extra_covariates):
        assembled["phenotype"] = phenotype
        assembled["busco"] = busco_completeness
        assembled["extra_covariates"] = extra_covariates
        return np.asarray(phenotype, float), np.ones((len(phenotype), 1))

    monkeypatch.setattr(solver_runner, "assemble_design_matrix", fake_assemble)
    calls = []

    def fake_solver(_x_pheno, _y_vec, _phylo_cov, **kwargs):
        calls.append(kwargs)
        return {
            "method": "fake_weighted" if kwargs["weights"] is not None else "fake",
            "beta": 0.1,
            "se_beta": 0.2,
            "z_beta": 3.0 if kwargs["weights"] is not None else 1.0,
            "wald_p": 0.01,
            "converged": True,
            "n_eff": 3.0,
            "rho_used": kwargs["rho_blend"],
            "solver_method": kwargs["family"],
            "solver_iterations": 2,
            "solver_condition": 1.0,
            "transform": "none",
        }

    rows = _solve_for_predictors(
        orthogroup_id="OG9",
        predictors=(np.array([1, 0, 1]), np.array([2, 0, 1])),
        prep=_fake_predictor_prep(),
        ridge_lambda=0.5,
        neff_threshold=1.0,
        rho=0.2,
        pad_length=5,
        predictor_source="matrix",
        solver_func=fake_solver,
    )

    _assert_fake_predictor_rows(rows)
    assert [call["family"] for call in calls] == [
        "bernoulli",
        "bernoulli",
        "poisson",
        "poisson",
    ]
    assert {call["pad_to_n"] for call in calls} == {5}
    np.testing.assert_array_equal(assembled["extra_covariates"], np.ones((3, 1)))


def test_solve_count_matrix_rows_skips_resume_and_checkpoints(tmp_path: Path):
    args = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        resume=True,
        checkpoint_every=2,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=8,
    )
    checkpoint = _resolve_checkpoint_path(args)
    write_checkpoint(
        [{"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.0}],
        checkpoint,
    )
    seen = []

    def fake_solve(**kwargs):
        seen.append(kwargs)
        assert kwargs["predictor_source"] == "matrix"
        presence, copy_number = kwargs["predictors"]
        return [
            {
                "orthogroup_id": kwargs["orthogroup_id"],
                "test_mode": "presence_absence",
                "presence_sum": int(presence.sum()),
                "copy_sum": int(copy_number.sum()),
            },
            {"orthogroup_id": kwargs["orthogroup_id"], "test_mode": "copy_number"},
        ]

    class Logger:
        def __init__(self):
            self.messages = []

        def put(self, msg):
            self.messages.append(msg)
            return True

    logger = Logger()
    rows = _solve_count_matrix_rows(
        family_ids=["OG1", "OG2", "OG3"],
        counts=np.array([[1, 0, 1], [0, 0, 0], [2, 0, 1]], dtype=float),
        prep={"species_list": ["A", "B", "C"]},
        args=args,
        rho=0.2,
        checkpoint_path=checkpoint,
        solve_func=fake_solve,
        progress_logger=logger,
        clock=iter([0.0, 1.0, 1.5, 2.0, 3.0, 3.2, 4.0]).__next__,
    )

    assert [call["orthogroup_id"] for call in seen] == ["OG2", "OG3"]
    assert [row["orthogroup_id"] for row in rows] == ["OG1", "OG2", "OG2", "OG3", "OG3"]
    assert logger.messages[0].startswith("[solver] OG 2/3 OG2")
    assert any("checkpoint ->" in msg for msg in logger.messages)
    ckpt = pd.read_csv(checkpoint)
    assert ckpt["orthogroup_id"].tolist() == ["OG1", "OG2", "OG2", "OG3", "OG3"]


def test_run_count_matrix_chunks_and_injects_solver(tmp_path: Path, capsys):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "OG2\t0\t2\t0\n" "OG3\t1\t1\t1\n",
        encoding="utf-8",
    )
    args = Namespace(
        count_matrix=str(count_matrix),
        count_matrix_sep="\t",
        chunk_index=1,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    calls = []

    def fake_solve(**kwargs):
        calls.append(kwargs["orthogroup_id"])
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    class Logger:
        def put(self, _msg):
            return True

    rows, n_families = run_count_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        solve_func=fake_solve,
        progress_logger=Logger(),
    )

    assert n_families == 3
    assert calls == ["OG3"]
    assert rows == [{"orthogroup_id": "OG3"}]
    assert "Chunk 1/2: OGs 2-2 (1 total)" in capsys.readouterr().out


def test_run_count_matrix_uses_parquet_matrix_cache(tmp_path: Path, capsys):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "OG2\t0\t2\t0\n" "OG3\t1\t1\t1\n",
        encoding="utf-8",
    )
    args = Namespace(
        count_matrix=str(count_matrix),
        count_matrix_sep="\t",
        matrix_cache=str(tmp_path / "counts.cache"),
        build_matrix_cache=True,
        matrix_read_batch_size=1,
        chunk_index=0,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
        solver_backend="auto",
        max_pql_dim=512,
    )
    calls = []

    def fake_solve(**kwargs):
        calls.append((kwargs["orthogroup_id"], kwargs["predictors"][1].tolist()))
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    rows, n_families = run_count_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        solve_func=fake_solve,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert n_families == 3
    assert calls == [("OG1", [1, 0, 1]), ("OG2", [0, 2, 0])]
    assert rows == [{"orthogroup_id": "OG1"}, {"orthogroup_id": "OG2"}]
    assert (tmp_path / "counts.cache" / "manifest.json").exists()
    assert args._matrix_store_mode == "cache"
    assert "Chunk 0/2: OGs 0-1 (2 total)" in capsys.readouterr().out


def test_matrix_store_cache_get_rows_aligns_requested_species(tmp_path: Path):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\nOG1\t1\t2\nOG2\t3\t4\n", encoding="utf-8"
    )
    cache = tmp_path / "counts.cache"
    build_matrix_cache(
        count_matrix,
        cache,
        ["A", "B"],
        chunksize=1,
        matrix_kind="count",
    )

    store = MatrixStore(cache_path=cache, species_list=["B", "C", "A"])
    rows = store.get_rows(["OG2", "missing", "OG1"])

    assert sorted(rows) == ["OG1", "OG2"]
    assert rows["OG1"].counts.tolist() == [2.0, 0.0, 1.0]
    assert rows["OG2"].row_index == 1
    assert (cache / "index.parquet").exists()


def test_matrix_store_sparse_cache_matches_dense_rows(tmp_path: Path):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t2\n" "OG2\t0\t0\t0\n" "OG3\t3\t4\t0\n",
        encoding="utf-8",
    )
    dense = tmp_path / "dense.cache"
    sparse = tmp_path / "sparse.cache"
    build_matrix_cache(count_matrix, dense, ["A", "B", "C"], chunksize=2)
    build_matrix_cache(
        count_matrix, sparse, ["A", "B", "C"], chunksize=2, layout="sparse"
    )

    dense_rows = list(
        MatrixStore(cache_path=dense, species_list=["C", "A"]).iter_rows()
    )
    sparse_rows = list(
        MatrixStore(cache_path=sparse, species_list=["C", "A"]).iter_rows()
    )

    assert [row.row_id for row in sparse_rows] == [row.row_id for row in dense_rows]
    assert [row.row_index for row in sparse_rows] == [
        row.row_index for row in dense_rows
    ]
    assert [row.counts.tolist() for row in sparse_rows] == [
        row.counts.tolist() for row in dense_rows
    ]
    selected = MatrixStore(
        cache_path=sparse, species_list=["B", "missing", "A"]
    ).get_row("OG3")
    assert selected is not None
    assert selected.counts.tolist() == [4.0, 0.0, 3.0]


def test_streaming_result_writer_matches_dataframe_outputs(tmp_path: Path):
    assert StreamingResultWriter is PackageStreamingResultWriter

    rows1 = [{"orthogroup_id": "OG1", "z_score": 1.0}]
    rows2 = [{"orthogroup_id": "OG2", "z_score": 2.0, "feature_type": "orthogroup"}]
    out_csv = tmp_path / "stats.csv"
    writer = StreamingResultWriter(out_csv, "both", batch_size=1)
    writer.append(rows1)
    writer.append(rows2)
    written = writer.close()

    assert written == [str(out_csv), str(out_csv.with_suffix(".parquet"))]
    csv_df = pd.read_csv(out_csv)
    pq_df = pd.read_parquet(out_csv.with_suffix(".parquet"))
    assert csv_df["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert pq_df["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert "feature_type" in csv_df.columns


def test_streaming_feature_rows_match_eager_alignment_and_chunking(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tC\tA\n" "OG1\t3\t1\n" "DUP1\t0\t2\n" "META1\t4\t0\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "META1\tmeta_family_copy_burden\tMETA_PARENT\n",
        encoding="utf-8",
    )
    species = ["A", "B", "C"]

    eager_ids, eager_counts, eager_meta = load_feature_bundle(
        matrix, species, metadata_path=metadata, sep="\t"
    )
    rows = list(
        iter_feature_matrix_rows(
            matrix,
            species,
            metadata_path=metadata,
            sep="\t",
            chunksize=1,
        )
    )

    assert count_feature_matrix_rows(matrix) == 3
    assert [row.feature_id for row in rows] == eager_ids
    np.testing.assert_array_equal(np.vstack([row.counts for row in rows]), eager_counts)
    assert rows[0].counts.tolist() == [1.0, 0.0, 3.0]
    assert rows[0].metadata["feature_type"] == "orthogroup"
    assert rows[1].metadata == eager_meta["DUP1"]

    counts = np.arange(9).reshape(3, 3)
    for chunk_index in range(5):
        _ids, _chunk, start, end = slice_family_chunk(eager_ids, counts, chunk_index, 2)
        assert feature_chunk_bounds(len(eager_ids), chunk_index, 2) == (start, end)

    chunk_rows = list(
        iter_feature_matrix_rows(
            matrix,
            species,
            metadata_path=metadata,
            sep="\t",
            chunksize=2,
            row_start=2,
            row_end=3,
        )
    )
    assert [row.feature_id for row in chunk_rows] == ["META1"]
    assert chunk_rows[0].metadata["feature_type"] == "meta_family_copy_burden"


def test_run_feature_matrix_streams_chunk_and_preserves_dynamic_modes(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "DUP1\t2\t0\t0\n" "XENO1\t0\t1\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "XENO1\txenolog_orthogroup\tOG2\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        orthofinder_results=None,
        chunk_index=1,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    seen = []

    def fake_solve_for_feature_row(**kwargs):
        seen.append(
            (
                kwargs["feature_id"],
                kwargs["counts_row"].tolist(),
                kwargs["feature_metadata"].get("feature_type"),
            )
        )
        return [
            {
                "orthogroup_id": kwargs["feature_id"],
                "test_mode": mode,
            }
            for mode, _response, _family in rrs.mode_specs_for_feature(
                kwargs["counts_row"], kwargs["feature_metadata"].get("feature_type")
            )
        ]

    monkeypatch.setattr(rrs, "_solve_for_feature_row", fake_solve_for_feature_row)

    rows, n_features, generated = run_feature_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert n_features == 3
    assert generated == {}
    assert args._feature_matrix_load_mode == "stream"
    assert seen == [
        ("XENO1", [0.0, 1.0, 1.0], "xenolog_orthogroup"),
    ]
    assert [row["test_mode"] for row in rows] == ["xenolog_presence", "xenolog_count"]
    assert "Chunk 1/2: features 2-2 (1 total)" in capsys.readouterr().out


def test_feature_matrix_stream_resume_skips_completed_without_solving(
    tmp_path: Path, monkeypatch
):
    import scripts.run_ridge_solver as rrs

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\nOG1\t1\t0\nOG2\t0\t2\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=None,
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        orthofinder_results=None,
        chunk_index=0,
        n_chunks=1,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=1,
        resume=True,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    checkpoint = _resolve_checkpoint_path(args)
    write_checkpoint(
        [{"orthogroup_id": "OG1", "test_mode": "presence_absence"}], checkpoint
    )
    seen = []

    def fake_solve_for_feature_row(**kwargs):
        seen.append(kwargs["feature_id"])
        return [{"orthogroup_id": kwargs["feature_id"], "test_mode": "copy_number"}]

    monkeypatch.setattr(rrs, "_solve_for_feature_row", fake_solve_for_feature_row)

    rows, _n_features, _generated = run_feature_matrix(
        args,
        {"species_list": ["A", "B"]},
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert seen == ["OG2"]
    assert [row["orthogroup_id"] for row in rows] == ["OG1", "OG2"]


def _write_reverse_score_feature_inputs(tmp_path: Path) -> tuple[Path, Path]:
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\tD\tE\tF\n"
        "OG1\t0\t0\t1\t0\t1\t1\n"
        "DUP1\t1\t2\t1\t0\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n",
        encoding="utf-8",
    )
    return matrix, metadata


def _reverse_score_prep() -> dict:
    return {
        "species_list": ["A", "B", "C", "D", "E", "F"],
        "phenotype": np.array([0, 0, 1, 1, 1, 0], dtype=float),
        "phylo_cov": np.eye(6),
        "busco": None,
        "covariates": None,
        "pc_covariates": np.empty((6, 0), dtype=float),
        "bridge_weights": np.ones(6, dtype=float),
        "n_eff": 6.0,
    }


def _reverse_score_feature_args(tmp_path: Path, matrix: Path, metadata: Path) -> Namespace:
    return Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=None,
        build_matrix_cache=False,
        orthofinder_results=None,
        chunk_index=0,
        n_chunks=1,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.1,
        neff_threshold=12.0,
        pad_length=0,
        solver_backend="reverse_score",
        max_pql_dim=512,
        screen_batch_size=2,
    )


def _scalar_reverse_score_feature_rows(
    matrix: Path, metadata: Path, prep: dict, args: Namespace
) -> list[dict]:
    scalar = []
    feature_ids, counts, metadata_by_id = load_feature_bundle(
        matrix, prep["species_list"], metadata_path=metadata, sep="\t"
    )
    for feature_id, row in zip(feature_ids, counts):
        scalar.extend(
            _solve_for_feature_row(
                feature_id=feature_id,
                counts_row=row,
                feature_metadata=metadata_by_id.get(feature_id, {}),
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=0.1,
                pad_length=args.pad_length,
                predictor_source="feature_matrix",
                solver_backend=args.solver_backend,
                max_pql_dim=args.max_pql_dim,
            )
        )
    return scalar


def _assert_reverse_score_rows_match_batch(rows: list[dict], scalar: list[dict]) -> None:
    assert [row["orthogroup_id"] for row in rows] == [
        row["orthogroup_id"] for row in scalar
    ]
    assert [row["test_mode"] for row in rows] == [row["test_mode"] for row in scalar]
    for row, scalar_row in zip(rows, scalar):
        for key in ("beta", "se", "z_score", "wald_p"):
            if np.isfinite(scalar_row[key]):
                assert row[key] == pytest.approx(scalar_row[key])
            else:
                assert np.isnan(row[key])


def test_feature_matrix_reverse_score_batch_matches_scalar_rows(tmp_path: Path):
    matrix, metadata = _write_reverse_score_feature_inputs(tmp_path)
    prep = _reverse_score_prep()
    args = _reverse_score_feature_args(tmp_path, matrix, metadata)

    rows, n_features, generated = run_feature_matrix(
        args,
        prep,
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )
    scalar = _scalar_reverse_score_feature_rows(matrix, metadata, prep, args)

    assert n_features == 2
    assert generated == {}
    _assert_reverse_score_rows_match_batch(rows, scalar)


def test_run_on_tree_uses_generated_predictors_and_skips_one_class(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    tree_path = tmp_path / "OG9_tree.txt"
    tree_path.write_text("(A:1,B:1,C:1);", encoding="utf-8")
    prep = {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
    }
    generated = {}

    def fake_generate(tree, species_list):
        generated["species_list"] = list(species_list)
        assert tree is not None
        return np.array([1, 0, 1]), np.array([2, 0, 1])

    def fake_solve_for_predictors(**kwargs):
        assert kwargs["orthogroup_id"] == "OG9"
        assert kwargs["predictor_source"] == "tree"
        np.testing.assert_array_equal(kwargs["predictors"][0], [1, 0, 1])
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    monkeypatch.setattr(rrs, "generate_predictors_from_tree", fake_generate)
    monkeypatch.setattr(rrs, "_solve_for_predictors", fake_solve_for_predictors)

    rows = rrs.run_on_tree(
        tree_path,
        prep,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.2,
        pad_length=8,
    )

    assert rows == [{"orthogroup_id": "OG9"}]
    assert generated["species_list"] == ["A", "B", "C"]

    def raise_one_class(**_kwargs):
        raise ValueError("only one class in phenotype")

    monkeypatch.setattr(rrs, "_solve_for_predictors", raise_one_class)
    assert (
        rrs.run_on_tree(
            tree_path,
            prep,
            ridge_lambda=0.5,
            neff_threshold=12.0,
            rho=0.2,
            pad_length=8,
        )
        == []
    )
    assert "Skipping OG9_tree.txt" in capsys.readouterr().err

    def raise_other_error(**_kwargs):
        raise ValueError("bad predictor shape")

    monkeypatch.setattr(rrs, "_solve_for_predictors", raise_other_error)
    with pytest.raises(ValueError, match="bad predictor shape"):
        rrs.run_on_tree(
            tree_path,
            prep,
            ridge_lambda=0.5,
            neff_threshold=12.0,
            rho=0.2,
            pad_length=8,
        )


def test_main_count_matrix_path_writes_outputs_meta_and_provenance(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    out_csv = tmp_path / "stats.csv"
    out_meta = tmp_path / "solver_meta.json"
    checkpoint = tmp_path / "checkpoints" / "stats.checkpoint.csv"
    checkpoint.parent.mkdir()
    checkpoint.write_text("orthogroup_id,test_mode\nOG1,presence_absence\n")
    args = Namespace(
        prep_npz=str(tmp_path / "prep.npz"),
        count_matrix=str(tmp_path / "counts.tsv"),
        count_matrix_sep="\t",
        gene_tree_list=None,
        gene_tree_glob=None,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho_blend=0.1,
        auto_rho=True,
        pad_length=8,
        chunk_index=0,
        n_chunks=1,
        checkpoint_every=1,
        checkpoint_path=None,
        resume=False,
        out_csv=str(out_csv),
        out_format="csv",
        out_meta=str(out_meta),
        matrix_read_batch_size=20000,
        matrix_cache_layout="dense",
        solver_backend="auto",
        max_pql_dim=512,
    )
    prep = {
        "species_list": ["A", "B"],
        "phylo_cov": np.eye(2),
        "phenotype": np.array([1, 0]),
    }
    provenance = {}

    monkeypatch.setattr(rrs, "load_prep_bundle", lambda _path: prep)
    monkeypatch.setattr(
        rrs, "validate_prep_bundle", lambda loaded: assert_same(loaded, prep)
    )
    monkeypatch.setattr(rrs, "find_optimal_rho", lambda _phylo_cov, target_neff: 0.2)
    monkeypatch.setattr(
        rrs,
        "run_count_matrix",
        lambda _args, _prep, rho, **_kwargs: (
            [
                {
                    "orthogroup_id": "OG1",
                    "test_mode": "presence_absence",
                    "z_score": 1.5,
                }
            ],
            1,
        ),
    )

    def fake_write_provenance(path, **kwargs):
        provenance["path"] = path
        provenance.update(kwargs)

    monkeypatch.setattr(rrs, "write_provenance", fake_write_provenance)

    rrs.main(args)

    assert pd.read_csv(out_csv)["orthogroup_id"].tolist() == ["OG1"]
    meta = pd.read_json(out_meta, typ="series").to_dict()
    assert meta["families_matrix"] == 1
    assert meta["gene_trees"] == 0
    assert meta["rho_blend"] == pytest.approx(0.25)
    assert meta["result_write_mode"] == "stream"
    assert provenance["outputs"] == [str(out_csv), str(out_meta), str(checkpoint)]
    assert provenance["extra"]["stage"] == "run_ridge_solver"
    assert "Auto-rho: optimal=0.2000" in capsys.readouterr().out


def assert_same(left, right):
    assert left is right


def test_build_parser_accepts_count_matrix_mode():
    import scripts.run_ridge_solver as rrs

    assert rrs.build_parser is package_build_parser

    args = rrs.build_parser().parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--count-matrix",
            "counts.tsv",
            "--out-format",
            "both",
            "--checkpoint-every",
            "0",
        ]
    )

    assert args.prep_npz == "prep.npz"
    assert args.count_matrix == "counts.tsv"
    assert args.out_format == "both"
    assert args.checkpoint_every == 0
