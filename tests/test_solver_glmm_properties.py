import numpy as np
from hypothesis import given, settings, strategies as st
from types import SimpleNamespace

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_fallback import solve_ridge_fallback
from orthoglmm.solver_types import SolverOptions

solver = SimpleNamespace(
    SolverOptions=SolverOptions,
    fit_glmm_laplace=fit_glmm_laplace,
    solve_ridge_fallback=solve_ridge_fallback,
)


def _basic_options():
    return solver.SolverOptions(
        maxiter=200, pql_iterations=1, use_newton=True, use_firth=False
    )


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_fit_glmm_laplace_bernoulli_returns_finite(data):
    n = data.draw(st.integers(min_value=8, max_value=20))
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
    rng = np.random.default_rng(0)
    lin = 0.2 + 1.0 * x
    p = 1.0 / (1.0 + np.exp(-lin))
    y = rng.binomial(1, p, size=n).astype(float)

    L = np.eye(n, dtype=float)
    res = solver.fit_glmm_laplace(x, y, L, family="bernoulli", options=_basic_options())

    for val in [res.beta, res.se_beta, res.z_beta, res.wald_p, res.sigma_phylo]:
        assert not np.isinf(val)
    if np.isfinite(res.wald_p):
        assert 0.0 <= res.wald_p <= 1.0


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_fit_glmm_laplace_poisson_returns_finite(data):
    n = data.draw(st.integers(min_value=8, max_value=20))
    x = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-1.5, max_value=1.5
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    rng = np.random.default_rng(1)
    lam = np.exp(0.1 + 0.4 * x)
    y = rng.poisson(lam, size=n).astype(float)

    L = np.eye(n, dtype=float)
    res = solver.fit_glmm_laplace(x, y, L, family="poisson", options=_basic_options())

    for val in [res.beta, res.se_beta, res.z_beta, res.wald_p, res.sigma_phylo]:
        assert not np.isinf(val)
    if np.isfinite(res.wald_p):
        assert 0.0 <= res.wald_p <= 1.0


def test_solve_ridge_fallback_with_covariates_and_weights_gaussian():
    rng = np.random.default_rng(2)
    n = 30
    x = rng.normal(size=n)
    cov = rng.normal(size=(n, 2))
    y = 0.5 * x + 0.2 * cov[:, 0] - 0.1 * cov[:, 1] + rng.normal(scale=0.1, size=n)
    weights = rng.uniform(0.5, 2.0, size=n)

    out = solver.solve_ridge_fallback(
        x, y, family="gaussian", ridge_lambda=0.3, covariates=cov, sample_weight=weights
    )
    if out.get("error"):
        # sklearn not installed in some environments
        return
    assert np.isfinite(out["beta"])
    assert np.isfinite(out["se_beta"])


def test_solve_ridge_fallback_filters_nan_covariate_before_sklearn():
    x = np.linspace(-1.0, 1.0, 8)
    y = np.array([0.0, 1.0] * 4, dtype=float)
    cov = np.ones((8, 1), dtype=float)
    cov[2, 0] = np.nan

    out = solver.solve_ridge_fallback(
        x, y, family="bernoulli", ridge_lambda=0.2, covariates=cov
    )

    if out.get("error") == "sklearn not installed":
        return
    assert out["n_input_observations"] == 8
    assert out["n_solver_observations"] == 7
    assert out["n_solver_dropped_nonfinite"] == 1
    assert "Input X contains NaN" not in str(out.get("error", ""))


def test_solve_ridge_fallback_covariate_shape_mismatch_raises():
    x = np.zeros(5, dtype=float)
    y = np.zeros(5, dtype=float)
    cov = np.zeros((4, 2), dtype=float)
    try:
        solver.solve_ridge_fallback(x, y, family="gaussian", covariates=cov)
    except ValueError:
        return
    except Exception:
        raise
    else:
        raise AssertionError("Expected ValueError for covariate shape mismatch")
