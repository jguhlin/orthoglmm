import numpy as np

from orthoglmm.solver_output import (
    effect_direction,
    failed_solver_result_fields,
    finite_float,
    response_summary_fields,
    solver_failure_flags,
    solver_model_family,
    solver_result_row,
)


def test_scalar_helpers_handle_invalid_values_and_modes():
    assert np.isnan(finite_float(None))
    assert np.isnan(finite_float("not numeric"))
    assert finite_float("1.25") == 1.25

    assert effect_direction(0.5) == "enriched"
    assert effect_direction(-0.5) == "depleted"
    assert effect_direction(0.0) == "neutral"
    assert effect_direction(float("nan"), z_score=-2.0) == "depleted"
    assert effect_direction(float("nan"), z_score=float("nan")) == "unknown"

    assert solver_model_family("presence_absence", None) == "bernoulli"
    assert solver_model_family("copy_number", None) == "poisson"
    assert solver_model_family("custom", None) == "unknown"
    assert solver_model_family("custom", "gaussian") == "gaussian"


def test_response_summary_fields_reports_prevalence_missingness_and_neff():
    summary = response_summary_fields(
        np.array([0.0, 1.0, 2.0, np.nan]),
        np.array([0.0, 1.0, 1.0, np.nan]),
        n_eff=3.0,
        neff_threshold=5.0,
    )

    assert summary["n_species"] == 4
    assert summary["feature_prevalence"] == 2 / 3
    assert summary["copy_number_mean"] == 1.0
    assert summary["finite_response_fraction"] == 0.75
    assert summary["too_rare"] is False
    assert summary["nearly_fixed"] is True
    assert summary["high_missingness"] is True
    assert summary["n_trait_positive"] == 2
    assert summary["n_trait_negative"] == 1
    assert summary["low_effective_sample"] is True

    assert response_summary_fields(None, None, n_eff=np.nan, neff_threshold=5.0) == {}


def test_solver_failure_flags_respect_explicit_status_fields():
    failed, warning, converged = solver_failure_flags(
        {
            "z_beta": np.nan,
            "wald_p": np.nan,
            "converged": True,
            "solver_failed": False,
            "convergence_warning": True,
        }
    )

    assert failed is False
    assert warning is True
    assert converged is True


def test_failed_solver_result_fields_share_invalid_result_schema():
    out = failed_solver_result_fields(
        error="bad input",
        method="invalid",
        sigma_phylo=0.0,
        diagnostics={
            "n_input_observations": 4,
            "n_solver_observations": 3,
            "n_solver_dropped_nonfinite": 1,
        },
    )

    assert np.isnan(out["beta"])
    assert np.isnan(out["wald_p"])
    assert out["method"] == "invalid"
    assert out["error"] == "bad input"
    assert out["converged"] is False
    assert out["success"] is False
    assert out["n_input_observations"] == 4
    assert out["n_solver_observations"] == 3
    assert out["n_solver_dropped_nonfinite"] == 1


def test_solver_result_row_combines_solver_diagnostics_and_metadata():
    row = solver_result_row(
        orthogroup_id="OG1",
        test_mode="presence_absence",
        predictor_source="feature_matrix",
        use_pc=False,
        weights_used=np.ones(4),
        res_w={
            "beta": -0.5,
            "se_beta": 0.2,
            "z_beta": -2.5,
            "wald_p": 0.012,
            "converged": True,
            "n_eff": 4.0,
            "rho_used": 0.1,
            "method": "weighted",
            "solver_method": "pql",
            "solver_iterations": 3,
            "solver_condition": "converged",
            "transform": "rank_inverse_normal",
        },
        res_uw={"z_beta": -1.5},
        feature_metadata={
            "feature_id": "ignored",
            "feature_type": "duplication_event",
            "parent_orthogroup_id": "PARENT",
        },
        response=np.array([0.0, 1.0, 1.0, 0.0]),
        phenotype=np.array([1.0, 0.0, 1.0, 0.0]),
        family="bernoulli",
        neff_threshold=5.0,
    )

    assert row["orthogroup_id"] == "OG1"
    assert row["feature_id"] == "OG1"
    assert row["model_family"] == "bernoulli"
    assert row["direction"] == "depleted"
    assert row["bridge_applied"] is True
    assert row["solver_failed"] is False
    assert row["convergence_status"] == "converged"
    assert row["z_score_unweighted"] == -1.5
    assert row["response_transform"] == "rank_inverse_normal"
    assert row["feature_type"] == "duplication_event"
    assert row["parent_orthogroup_id"] == "PARENT"
    assert row["low_effective_sample"] is True
