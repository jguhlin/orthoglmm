import numpy as np
import pytest

from orthoglmm.solver_robust import (
    RawSolverInputs,
    _finite_solver_inputs,
    run_null_permutations,
    solve_glmm_robust,
)
from orthoglmm.solver_types import SolverOptions


def test_finite_solver_inputs_filters_all_nonfinite_inputs():
    x = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    y = np.array([0.0, 1.0, 0.0, np.nan, 1.0])
    covariates = np.column_stack([np.arange(5, dtype=float), np.ones(5)])
    covariates[1, 0] = np.inf
    weights = np.array([1.0, 1.0, 1.0, 1.0, np.nan])

    x_out, y_out, p_out, offset_out, cov_out, weights_out, diag = _finite_solver_inputs(
        RawSolverInputs(
            x=x,
            y=y,
            P_cov=np.eye(5),
            offset=np.arange(5, dtype=float),
            covariates=covariates,
            weights=weights,
        )
    )

    np.testing.assert_allclose(x_out, [0.0])
    np.testing.assert_allclose(y_out, [0.0])
    np.testing.assert_allclose(p_out, np.eye(1))
    np.testing.assert_allclose(offset_out, [0.0])
    np.testing.assert_allclose(cov_out, [[0.0, 1.0]])
    np.testing.assert_allclose(weights_out, [1.0])
    assert diag == {
        "n_input_observations": 5,
        "n_solver_observations": 1,
        "n_solver_dropped_nonfinite": 4,
    }


def test_finite_solver_inputs_rejects_mismatched_optional_shapes():
    base = {
        "x": np.arange(3, dtype=float),
        "y": np.arange(3, dtype=float),
        "P_cov": np.eye(3),
        "offset": None,
        "covariates": None,
        "weights": None,
    }

    with pytest.raises(ValueError, match="offset length 2 does not match n=3"):
        _finite_solver_inputs(RawSolverInputs(**(base | {"offset": np.ones(2)})))
    with pytest.raises(ValueError, match="covariates shape"):
        _finite_solver_inputs(
            RawSolverInputs(**(base | {"covariates": np.ones((2, 1))}))
        )


def test_solve_glmm_robust_reports_invalid_filtered_bernoulli_response():
    out = solve_glmm_robust(
        np.arange(5, dtype=float),
        np.array([0.0, np.nan, np.nan, np.nan, 0.0]),
        np.eye(5),
        family="bernoulli",
        options=SolverOptions(max_pql_dim=4),
    )

    assert out["solver_condition"] == "invalid_inputs"
    assert out["success"] is False
    assert out["family_fit"] == "bernoulli"
    assert out["n_input_observations"] == 5
    assert out["n_solver_observations"] == 2
    assert out["n_solver_dropped_nonfinite"] == 3
    assert np.isnan(out["wald_p"])


def test_solve_glmm_robust_high_rho_uses_ridge_and_clamps_rho():
    x = np.linspace(-1.0, 1.0, 8)
    y = 0.5 + 0.25 * x

    out = solve_glmm_robust(
        x,
        y,
        np.eye(8),
        family="gaussian",
        rho_blend=2.0,
        neff_threshold=0.0,
        options=SolverOptions(max_pql_dim=64, ridge_lambda=0.1),
    )

    assert out["solver_condition"] == "high_rho"
    assert out["solver_method"] == "ridge"
    assert out["rho_used"] == 1.0
    assert out["n_eff"] == len(y)
    assert np.isfinite(out["z_beta"])


def test_solve_glmm_robust_exact_pql_guard_requires_explicit_capacity():
    with pytest.raises(ValueError, match="solver_backend=exact_pql requires pql_dim"):
        solve_glmm_robust(
            np.linspace(-1.0, 1.0, 8),
            np.linspace(0.0, 1.0, 8),
            np.eye(8),
            family="gaussian",
            solver_backend="exact_pql",
            options=SolverOptions(max_pql_dim=4),
        )


def test_run_null_permutations_force_ridge_is_reproducible():
    x = np.array([0.0, 1.0, 0.0, 1.0, 0.5, 0.25])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

    first = run_null_permutations(
        x,
        y,
        np.eye(6),
        n_perms=5,
        chunk=2,
        seed=11,
        rho_blend=1.0,
    )
    second = run_null_permutations(
        x,
        y,
        np.eye(6),
        n_perms=5,
        chunk=2,
        seed=11,
        rho_blend=1.0,
    )

    assert first.shape == (5,)
    assert np.all(np.isfinite(first))
    np.testing.assert_allclose(first, second)
