import numpy as np

from orthoglmm.solver_robust import (
    _PHYLO_FACTOR_CACHE,
    _cached_blended_covariance,
    solve_glmm_robust,
)
from orthoglmm.solver_types import SolverOptions


def test_solve_glmm_robust_factor_cache_preserves_repeated_results():
    _PHYLO_FACTOR_CACHE.clear()
    x = np.linspace(-1.0, 1.0, 18)
    y = 0.2 + 0.5 * x + np.sin(x)
    P = 0.25 * np.ones((18, 18)) + 0.75 * np.eye(18)

    first = solve_glmm_robust(
        x,
        y,
        P,
        family="gaussian",
        rho_blend=0.2,
        ridge_lambda=0.1,
        max_iter=3,
    )
    cache_size_after_first = len(_PHYLO_FACTOR_CACHE)
    second = solve_glmm_robust(
        x,
        y,
        P,
        family="gaussian",
        rho_blend=0.2,
        ridge_lambda=0.1,
        max_iter=3,
    )

    assert cache_size_after_first >= 1
    assert len(_PHYLO_FACTOR_CACHE) == cache_size_after_first
    first_z = first.get("z_beta", first.get("z_score"))
    second_z = second.get("z_beta", second.get("z_score"))
    assert np.isclose(first_z, second_z, equal_nan=True)
    assert first["solver_condition"] == second["solver_condition"]


def test_solve_glmm_robust_factor_cache_distinguishes_same_shape_covariances():
    _PHYLO_FACTOR_CACHE.clear()
    P1 = 0.20 * np.ones((10, 10)) + 0.80 * np.eye(10)
    P2 = 0.45 * np.ones((10, 10)) + 0.55 * np.eye(10)

    blend1, n_eff1, key1 = _cached_blended_covariance(P1, 0.1, "gaussian")
    blend2, n_eff2, key2 = _cached_blended_covariance(P2, 0.1, "gaussian")
    blend1_repeat, n_eff1_repeat, key1_repeat = _cached_blended_covariance(
        P1.copy(), 0.1, "gaussian"
    )

    assert key1 != key2
    assert key1 == key1_repeat
    assert len(_PHYLO_FACTOR_CACHE) == 2
    assert not np.allclose(blend1, blend2)
    np.testing.assert_allclose(blend1_repeat, blend1, rtol=0, atol=0)
    np.testing.assert_allclose(n_eff1_repeat, n_eff1, rtol=0, atol=0)
    assert np.isfinite(n_eff2)


def test_solve_glmm_robust_uses_ridge_when_pql_dimension_exceeds_guard():
    n = 24
    x = np.linspace(-1.0, 1.0, n)
    y = 0.2 + 0.5 * x
    P = np.eye(n, dtype=float)
    opts = SolverOptions(max_pql_dim=10, ridge_lambda=0.1)

    out = solve_glmm_robust(
        x,
        y,
        P,
        family="gaussian",
        rho_blend=0.0,
        neff_threshold=0.0,
        options=opts,
    )

    assert out["solver_condition"] == "large_n_pc_ridge"
    assert out["solver_method"] == "pc_ridge"
    assert out["pql_dim"] > out["max_pql_dim"]


def test_solve_glmm_robust_filters_nan_covariate_before_pc_ridge():
    n = 12
    x = np.linspace(-1.0, 1.0, n)
    y = np.array([0.0, 1.0] * 6, dtype=float)
    covariates = np.column_stack([np.linspace(0.0, 1.0, n), np.ones(n)])
    covariates[3, 0] = np.nan
    P = np.eye(n, dtype=float)

    out = solve_glmm_robust(
        x,
        y,
        P,
        family="bernoulli",
        covariates=covariates,
        options=SolverOptions(max_pql_dim=8, ridge_lambda=0.1),
    )

    assert out["solver_condition"] == "large_n_pc_ridge"
    assert out["n_input_observations"] == n
    assert out["n_solver_observations"] == n - 1
    assert out["n_solver_dropped_nonfinite"] == 1
    assert "Input X contains NaN" not in str(out.get("error", ""))


def test_solve_glmm_robust_reports_untestable_after_nan_filtering():
    n = 6
    x = np.linspace(-1.0, 1.0, n)
    y = np.array([0.0, np.nan, np.nan, np.nan, np.nan, 0.0], dtype=float)

    out = solve_glmm_robust(
        x,
        y,
        np.eye(n, dtype=float),
        family="bernoulli",
        options=SolverOptions(max_pql_dim=4, ridge_lambda=0.1),
    )

    assert out["solver_condition"] == "invalid_inputs"
    assert out["success"] is False
    assert np.isnan(out["wald_p"])
    assert out["n_input_observations"] == n
    assert out["n_solver_observations"] == 2
    assert out["n_solver_dropped_nonfinite"] == 4


def test_large_n_auto_guard_does_not_blend_dense_covariance(monkeypatch):
    def fail_blend(*_args, **_kwargs):
        raise AssertionError("dense covariance blend should not be called")

    monkeypatch.setattr(
        "orthoglmm.solver_robust._cached_blended_covariance", fail_blend
    )
    n = 20
    out = solve_glmm_robust(
        np.linspace(-1.0, 1.0, n),
        np.linspace(0.0, 1.0, n),
        np.eye(n),
        family="gaussian",
        options=SolverOptions(max_pql_dim=8, ridge_lambda=0.1),
    )

    assert out["solver_condition"] == "large_n_pc_ridge"
