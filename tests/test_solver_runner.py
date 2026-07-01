import numpy as np

import orthoglmm.solver_runner as runner


def _prep() -> dict:
    return {
        "phenotype": np.array([1.0, 0.0, 1.0, 0.0]),
        "phylo_cov": np.eye(4, dtype=float),
        "busco": None,
        "covariates": np.arange(4, dtype=float).reshape(-1, 1),
        "pc_covariates": np.column_stack(
            [np.linspace(0.0, 1.0, 4), np.linspace(1.0, 0.0, 4)]
        ),
        "bridge_weights": np.array([1.0, 2.0, 1.5, 1.0]),
        "n_eff": 3.5,
    }


def _fake_result(beta: float, *, method: str = "fake") -> dict:
    return {
        "beta": beta,
        "se_beta": 0.25,
        "z_beta": beta / 0.25,
        "wald_p": 0.05,
        "converged": True,
        "success": True,
        "method": method,
        "n_eff": 4.0,
        "rho_used": 0.0,
        "solver_method": method,
        "solver_iterations": 1,
        "solver_condition": "fake_converged",
    }


def test_pc_fallback_and_covariate_routing():
    prep = _prep()

    assert runner.use_pc_fallback(prep, 4.0)
    assert not runner.use_pc_fallback(prep, 3.0)
    assert runner.use_pc_fallback(prep, 1.0, max_pql_dim=6)
    assert runner.use_pc_fallback(prep, 1.0, solver_backend="pc_score")

    covs, weights = runner.solver_covariates_and_weights(prep, False)
    np.testing.assert_allclose(covs, prep["covariates"])
    np.testing.assert_allclose(weights, prep["bridge_weights"])

    covs, weights = runner.solver_covariates_and_weights(prep, True)
    assert covs.shape == (4, 3)
    assert weights is None

    covs, weights = runner.solver_covariates_and_weights(prep, False, "pc_score")
    assert covs.shape == (4, 3)
    assert weights is None


def test_solve_response_pair_runs_weighted_and_unweighted_fake_solver():
    calls = []

    def fake_solver(_x, y, _p, **kwargs):
        calls.append(kwargs)
        weight_offset = 1.0 if kwargs["weights"] is not None else 2.0
        return _fake_result(float(np.sum(y)) + weight_offset)

    res_w, res_uw = runner.solve_response_pair(
        x_pheno=np.array([1.0, 0.0, 1.0, 0.0]),
        y_vec=np.array([0.0, 1.0, 1.0, 0.0]),
        phylo_cov=np.eye(4),
        covariates=None,
        weights_used=np.ones(4),
        family="bernoulli",
        ridge_lambda=0.1,
        neff_threshold=1.0,
        rho=0.0,
        pad_target=4,
        use_pc=False,
        solver_func=fake_solver,
    )

    assert [call["weights"] is not None for call in calls] == [True, False]
    assert calls[0]["options"].ridge_lambda == 0.1
    assert res_w["beta"] == 3.0
    assert res_uw["beta"] == 4.0

    calls.clear()
    res_pc_w, res_pc_uw = runner.solve_response_pair(
        x_pheno=np.array([1.0, 0.0, 1.0, 0.0]),
        y_vec=np.array([0.0, 1.0, 1.0, 0.0]),
        phylo_cov=np.eye(4),
        covariates=None,
        weights_used=None,
        family="bernoulli",
        ridge_lambda=0.1,
        neff_threshold=1.0,
        rho=0.0,
        pad_target=4,
        use_pc=True,
        solver_func=fake_solver,
    )

    assert len(calls) == 1
    assert res_pc_w == res_pc_uw


def test_solve_for_feature_row_uses_feature_type_modes_with_fake_solver():
    def fake_solver(_x, y, _p, **_kwargs):
        return _fake_result(float(np.mean(y)), method="fake_solver")

    rows = runner.solve_for_feature_row(
        feature_id="OGX",
        counts_row=np.array([0.0, 2.0, 3.0, 0.0]),
        feature_metadata={
            "feature_type": "duplication_event",
            "parent_orthogroup_id": "PARENT",
        },
        prep=_prep(),
        ridge_lambda=0.1,
        neff_threshold=1.0,
        rho=0.0,
        pad_length=None,
        predictor_source="unit",
        solver_func=fake_solver,
    )

    assert [row["test_mode"] for row in rows] == [
        "duplication_presence",
        "duplication_count",
    ]
    assert [row["model_family"] for row in rows] == ["bernoulli", "poisson"]
    assert {row["parent_orthogroup_id"] for row in rows} == {"PARENT"}
    assert all(row["bridge_applied"] for row in rows)


def test_exact_response_cache_reuses_default_robust_solver(monkeypatch):
    calls = []

    def fake_solver(_x, y, _p, **kwargs):
        calls.append((tuple(np.asarray(y, float)), kwargs["weights"] is not None))
        return _fake_result(float(len(calls)), method="cached_fake")

    monkeypatch.setattr(runner, "solve_glmm_robust", fake_solver)
    runner.EXACT_RESPONSE_RESULT_CACHE.clear()
    prep = _prep()
    predictors = (
        np.array([0.0, 1.0, 1.0, 0.0]),
        np.array([0.0, 2.0, 3.0, 0.0]),
    )

    first = runner.solve_for_predictors(
        orthogroup_id="OG1",
        predictors=predictors,
        prep=prep,
        ridge_lambda=0.1,
        neff_threshold=1.0,
        rho=0.0,
        pad_length=None,
        predictor_source="unit",
        solver_func=fake_solver,
    )
    second = runner.solve_for_predictors(
        orthogroup_id="OG1",
        predictors=predictors,
        prep=prep,
        ridge_lambda=0.1,
        neff_threshold=1.0,
        rho=0.0,
        pad_length=None,
        predictor_source="unit",
        solver_func=fake_solver,
    )

    assert len(calls) == 4
    assert len(runner.EXACT_RESPONSE_RESULT_CACHE) == 2
    assert [row["z_score_weighted"] for row in first] == [
        row["z_score_weighted"] for row in second
    ]
