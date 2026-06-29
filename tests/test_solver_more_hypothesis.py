import numpy as np
import jax.numpy as jnp
import pytest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from hypothesis import given, settings, strategies as st

from orthoglmm.elastic_phylo import ElasticPhyloKernel
from orthoglmm.solver_elastic import fit_glmm_laplace_elastic
from orthoglmm.solver_fallback import _warm_start, solve_ridge_fallback
from orthoglmm.solver_pql import _linear_predictor, _pql_loss
from orthoglmm.solver_robust import (
    _PHYLO_FACTOR_CACHE,
    _cached_blended_covariance,
    solve_glmm_robust,
)
from orthoglmm.solver_types import ElasticSolverResult, SolverOptions
from orthoglmm.solver_utils import _BRIDGE_INVERSE_CACHE, get_bridge_weights

solver = SimpleNamespace(
    _linear_predictor=_linear_predictor,
    _pql_loss=_pql_loss,
    solve_ridge_fallback=solve_ridge_fallback,
    _PHYLO_FACTOR_CACHE=_PHYLO_FACTOR_CACHE,
    solve_glmm_robust=solve_glmm_robust,
    _cached_blended_covariance=_cached_blended_covariance,
    SolverOptions=SolverOptions,
    fit_glmm_laplace_elastic=fit_glmm_laplace_elastic,
    ElasticSolverResult=ElasticSolverResult,
    _warm_start=_warm_start,
    _BRIDGE_INVERSE_CACHE=_BRIDGE_INVERSE_CACHE,
    get_bridge_weights=get_bridge_weights,
)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_linear_predictor_mask_zero_zeros_random_effect(data):
    n = data.draw(st.integers(min_value=1, max_value=20))
    x = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-5, max_value=5
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    offset = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    cov = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-3, max_value=3
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    covariates = cov.reshape(-1, 1)
    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)

    alpha = 0.5
    beta = -1.25
    gamma = np.array([0.7], dtype=float)
    log_sigma = 0.1
    u_raw = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    params = np.concatenate([[alpha, beta], gamma, [log_sigma], u_raw])

    pred = np.asarray(
        solver._linear_predictor(
            jnp.array(params),
            jnp.array(x),
            jnp.array(offset),
            jnp.array(covariates),
            jnp.array(L),
            jnp.array(mask),
        ),
        dtype=float,
    )

    expected = alpha + beta * x + offset + covariates @ gamma
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-10)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_pql_loss_independent_of_y_when_mask_zero(data):
    n = data.draw(st.integers(min_value=1, max_value=15))
    x = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    y1 = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    y2 = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)
    offset = np.zeros(n, dtype=float)
    weights = np.ones(n, dtype=float)

    alpha = 0.1
    beta = 0.2
    log_sigma = -0.3
    u_raw = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-1, max_value=1
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    params = np.concatenate([[alpha, beta], [log_sigma], u_raw])

    loss1 = solver._pql_loss(
        jnp.array(params),
        jnp.array(x),
        jnp.array(y1),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )
    loss2 = solver._pql_loss(
        jnp.array(params),
        jnp.array(x),
        jnp.array(y2),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )

    np.testing.assert_allclose(
        np.array(loss1, dtype=float), np.array(loss2, dtype=float), rtol=0, atol=1e-12
    )


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_pql_loss_ridge_penalty_increases_with_beta(data):
    n = data.draw(st.integers(min_value=1, max_value=10))
    x = np.zeros(n, dtype=float)
    y = np.zeros(n, dtype=float)
    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)
    offset = np.zeros(n, dtype=float)
    weights = np.ones(n, dtype=float)

    beta_small = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-0.5, max_value=0.5)
    )
    beta_large = beta_small + np.sign(beta_small if beta_small != 0 else 1.0) * 1.0

    alpha = 0.0
    log_sigma = 0.0
    u_raw = np.zeros(n, dtype=float)

    params_small = np.concatenate([[alpha, beta_small], [log_sigma], u_raw])
    params_large = np.concatenate([[alpha, beta_large], [log_sigma], u_raw])

    loss_small = solver._pql_loss(
        jnp.array(params_small),
        jnp.array(x),
        jnp.array(y),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )
    loss_large = solver._pql_loss(
        jnp.array(params_large),
        jnp.array(x),
        jnp.array(y),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )

    assert float(loss_large) > float(loss_small)


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_solve_ridge_fallback_gaussian_zero_x_beta_zero(data):
    n = data.draw(st.integers(min_value=5, max_value=80))
    x = np.zeros(n, dtype=float)
    y = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-5, max_value=5
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    out = solver.solve_ridge_fallback(x, y, family="gaussian", ridge_lambda=0.5)
    assert out.get("method") == "fallback_ridge"
    assert np.isfinite(out.get("beta"))
    assert np.isfinite(out.get("se_beta"))
    assert abs(out.get("beta")) < 1e-9


def test_solve_glmm_robust_factor_cache_preserves_repeated_results():
    solver._PHYLO_FACTOR_CACHE.clear()
    x = np.linspace(-1.0, 1.0, 18)
    y = 0.2 + 0.5 * x + np.sin(x)
    P = 0.25 * np.ones((18, 18)) + 0.75 * np.eye(18)

    first = solver.solve_glmm_robust(
        x,
        y,
        P,
        family="gaussian",
        rho_blend=0.2,
        ridge_lambda=0.1,
        max_iter=3,
    )
    cache_size_after_first = len(solver._PHYLO_FACTOR_CACHE)
    second = solver.solve_glmm_robust(
        x,
        y,
        P,
        family="gaussian",
        rho_blend=0.2,
        ridge_lambda=0.1,
        max_iter=3,
    )

    assert cache_size_after_first >= 1
    assert len(solver._PHYLO_FACTOR_CACHE) == cache_size_after_first
    first_z = first.get("z_beta", first.get("z_score"))
    second_z = second.get("z_beta", second.get("z_score"))
    assert np.isclose(first_z, second_z, equal_nan=True)
    assert first["solver_condition"] == second["solver_condition"]


def test_solve_glmm_robust_factor_cache_distinguishes_same_shape_covariances():
    solver._PHYLO_FACTOR_CACHE.clear()
    x = np.linspace(-1.0, 1.0, 10)
    y = 0.2 + 0.5 * x
    P1 = 0.20 * np.ones((10, 10)) + 0.80 * np.eye(10)
    P2 = 0.45 * np.ones((10, 10)) + 0.55 * np.eye(10)

    blend1, n_eff1, key1 = solver._cached_blended_covariance(P1, 0.1, "gaussian")
    blend2, n_eff2, key2 = solver._cached_blended_covariance(P2, 0.1, "gaussian")
    blend1_repeat, n_eff1_repeat, key1_repeat = solver._cached_blended_covariance(
        P1.copy(), 0.1, "gaussian"
    )

    assert key1 != key2
    assert key1 == key1_repeat
    assert len(solver._PHYLO_FACTOR_CACHE) == 2
    assert not np.allclose(blend1, blend2)
    np.testing.assert_allclose(blend1_repeat, blend1, rtol=0, atol=0)
    np.testing.assert_allclose(n_eff1_repeat, n_eff1, rtol=0, atol=0)
    assert np.isfinite(n_eff2)


def test_solve_glmm_robust_uses_ridge_when_pql_dimension_exceeds_guard():
    n = 24
    x = np.linspace(-1.0, 1.0, n)
    y = 0.2 + 0.5 * x
    P = np.eye(n, dtype=float)
    opts = solver.SolverOptions(max_pql_dim=10, ridge_lambda=0.1)

    out = solver.solve_glmm_robust(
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

    out = solver.solve_glmm_robust(
        x,
        y,
        P,
        family="bernoulli",
        covariates=covariates,
        options=solver.SolverOptions(max_pql_dim=8, ridge_lambda=0.1),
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

    out = solver.solve_glmm_robust(
        x,
        y,
        np.eye(n, dtype=float),
        family="bernoulli",
        options=solver.SolverOptions(max_pql_dim=4, ridge_lambda=0.1),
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

    monkeypatch.setattr(solver, "_cached_blended_covariance", fail_blend)
    n = 20
    out = solver.solve_glmm_robust(
        np.linspace(-1.0, 1.0, n),
        np.linspace(0.0, 1.0, n),
        np.eye(n),
        family="gaussian",
        options=solver.SolverOptions(max_pql_dim=8, ridge_lambda=0.1),
    )

    assert out["solver_condition"] == "large_n_pc_ridge"


def test_elastic_solver_raises_before_dense_hessian_when_dimension_exceeds_guard():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write("(A:0.1,B:0.1,C:0.1);")
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)
        x = np.linspace(-1.0, 1.0, kernel.n_nodes)
        y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)[: kernel.n_nodes]
        opts = solver.SolverOptions(max_pql_dim=3)

        with pytest.raises(ValueError, match="Elastic solver parameter dimension"):
            solver.fit_glmm_laplace_elastic(x, y, kernel, options=opts)
    finally:
        Path(tree_path).unlink(missing_ok=True)


def test_elastic_solver_returns_solver_result_fields_on_tiny_tree():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write("(A:0.1,B:0.1);")
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)
        x = np.linspace(-1.0, 1.0, kernel.n_nodes)
        y = np.array([0.0, 1.0, 0.0], dtype=float)[: kernel.n_nodes]
        opts = solver.SolverOptions(maxiter=1, use_newton=False, max_pql_dim=64)

        res = solver.fit_glmm_laplace_elastic(x, y, kernel, options=opts)

        assert isinstance(res, solver.ElasticSolverResult)
        assert np.isfinite(res.beta) or np.isnan(res.beta)
        assert hasattr(res, "sigma_phylo")
        assert hasattr(res, "wald_p")
        assert len(res.branch_scalars) == kernel.n_branches
    finally:
        Path(tree_path).unlink(missing_ok=True)


def test_warm_start_handles_constant_bernoulli_response():
    warm = solver._warm_start(
        np.arange(6, dtype=float), np.ones(6, dtype=float), "bernoulli"
    )
    assert warm.shape == (2,)
    assert np.all(np.isfinite(warm))
    assert warm[0] > 0
    assert abs(warm[1]) < 1e-12


def test_warm_start_gaussian_matches_least_squares():
    x = np.linspace(-2.0, 2.0, 9)
    y = 1.5 - 0.75 * x
    warm = solver._warm_start(x, y, "gaussian")
    assert np.allclose(warm, [1.5, -0.75], atol=1e-10)


def test_bridge_inverse_cache_reuses_covariance_factor():
    solver._BRIDGE_INVERSE_CACHE.clear()
    cov = 0.2 * np.ones((5, 5)) + 0.8 * np.eye(5)
    y = np.array([0, 1, 0, 1, 0], dtype=float)
    first = solver.get_bridge_weights(y, cov)
    second = solver.get_bridge_weights(1.0 - y, cov)

    assert len(solver._BRIDGE_INVERSE_CACHE) == 1
    assert np.all(np.isfinite(first))
    assert np.all(np.isfinite(second))


def test_bridge_inverse_cache_distinguishes_same_shape_covariances():
    solver._BRIDGE_INVERSE_CACHE.clear()
    y = np.array([0, 1, 0, 1, 0], dtype=float)
    cov1 = 0.2 * np.ones((5, 5)) + 0.8 * np.eye(5)
    cov2 = 0.4 * np.ones((5, 5)) + 0.6 * np.eye(5)

    w1 = solver.get_bridge_weights(y, cov1)
    w2 = solver.get_bridge_weights(y, cov2)
    w1_repeat = solver.get_bridge_weights(1.0 - y, cov1.copy())

    assert len(solver._BRIDGE_INVERSE_CACHE) == 2
    assert np.all(np.isfinite(w1))
    assert np.all(np.isfinite(w2))
    assert np.all(np.isfinite(w1_repeat))
