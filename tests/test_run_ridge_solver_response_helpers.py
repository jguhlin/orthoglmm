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
