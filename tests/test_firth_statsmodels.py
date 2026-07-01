import numpy as np
import pytest

statsmodels = pytest.importorskip("statsmodels.api")
scipy_opt = pytest.importorskip("scipy.optimize")

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_firth import FirthRunRequest, _run_firth_refit
from orthoglmm.solver_types import SolverOptions


def _identity_cholesky(n: int) -> np.ndarray:
    return np.eye(n)


def test_laplace_matches_statsmodels_on_easy_case():
    rng = np.random.default_rng(42)
    n = 400
    x = rng.standard_normal(n)
    logits = 0.8 + 1.4 * x
    p = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, p)

    X = np.column_stack([np.ones(n), x])
    sm_model = statsmodels.Logit(y, X)
    sm_result = sm_model.fit(disp=0)

    opts = SolverOptions(
        use_newton=False,
        pql_iterations=1,
        ridge_lambda=1e-6,
        focal_ridge_lambda=1e-6,
        use_firth=True,
        firth_ridge_lambda=1e-6,
        firth_max_iter=60,
    )
    res = fit_glmm_laplace(
        x, y, _identity_cholesky(n), family="bernoulli", options=opts
    )

    np.testing.assert_allclose(
        [res.alpha, res.beta], sm_result.params, rtol=5e-2, atol=5e-2
    )


def test_firth_matches_numpy_objective():
    rng = np.random.default_rng(7)
    n = 60
    x = rng.standard_normal(n)
    logits = -0.2 + 0.9 * x
    p = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, p)

    X = np.column_stack([np.ones(n), x])

    def numpy_firth_loss(beta: np.ndarray) -> float:
        logits_np = X @ beta
        probs = 1.0 / (1.0 + np.exp(-logits_np))
        log_lik = np.sum(
            y * np.log(probs + 1e-12) + (1 - y) * np.log(1 - probs + 1e-12)
        )
        w = np.clip(probs * (1.0 - probs), 1e-9, None)
        fisher = X.T @ (w[:, None] * X) + 1e-6 * np.eye(X.shape[1])
        penalty = 0.5 * np.linalg.slogdet(fisher)[1]
        return -(log_lik + penalty)

    scipy_res = scipy_opt.minimize(
        numpy_firth_loss, x0=np.zeros(2), method="BFGS", tol=1e-6
    )
    beta_scipy = scipy_res.x

    mask = np.ones(n)
    firth_res = _run_firth_refit(
        FirthRunRequest(
            x=x,
            y=y,
            covariates=None,
            offset=np.zeros(n),
            weights=np.ones(n),
            mask=mask,
            beta_init=np.zeros(2),
            opts=SolverOptions(
                use_firth=True, firth_ridge_lambda=0.0, firth_max_iter=60
            ),
        )
    )
    assert firth_res and firth_res["success"]
    beta_jax = np.asarray(firth_res["beta"])
    np.testing.assert_allclose(beta_jax, beta_scipy, rtol=5e-2, atol=5e-2)


def test_firth_handles_perfect_separation():
    x = np.array([-4.0, -2.0, -1.0, 0.5, 1.0, 3.0])
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    X = np.column_stack([np.ones_like(x), x])

    sm_model = statsmodels.Logit(y, X)
    sm_exploded = False
    try:
        sm_res = sm_model.fit(disp=0, maxiter=50)
        sm_exploded = bool(np.any(np.abs(sm_res.params) > 20))
    except Exception:
        sm_exploded = True

    mask = np.ones_like(x)
    firth_res = _run_firth_refit(
        FirthRunRequest(
            x=x,
            y=y,
            covariates=None,
            offset=np.zeros_like(x),
            weights=np.ones_like(x),
            mask=mask,
            beta_init=np.zeros(2),
            opts=SolverOptions(use_firth=True, firth_max_iter=60),
        )
    )
    assert firth_res and firth_res["success"]
    beta = np.asarray(firth_res["beta"])
    assert np.all(np.isfinite(beta))
    assert np.all(np.abs(beta) < 10.0)
    assert sm_exploded, "Statsmodels unexpectedly converged cleanly under separation"
