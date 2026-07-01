import numpy as np

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_firth import FirthRunRequest, _run_firth_refit
from orthoglmm.solver_smoke import simple_smoke_test
from orthoglmm.solver_types import SolverOptions
from orthoglmm.solver_utils import assemble_design_matrix, get_bridge_weights


def test_simple_smoke_runs_and_produces_finite_stats():
    res = simple_smoke_test()
    for fam, out in res.items():
        assert np.isfinite(out.beta), f"beta not finite for {fam}"
        assert np.isfinite(out.z_beta), f"z not finite for {fam}"
        assert out.hessian_ok, f"hessian failed for {fam}"


def test_fit_glmm_laplace_converges_on_easy_logistic():
    rng = np.random.default_rng(123)
    n = 40
    x = rng.standard_normal(n)
    eta = 2.5 * x
    p = 1.0 / (1.0 + np.exp(-eta))
    y = rng.binomial(1, p)
    L = np.eye(n)
    opts = SolverOptions(maxiter=8, grad_tol=0.2, tol=5e-3, use_newton=False)
    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)
    assert abs(res.beta) > 1.0
    assert res.max_grad < 1.0
    assert np.isfinite(res.se_beta)


def test_fit_glmm_laplace_converges_on_easy_logistic_newton():
    rng = np.random.default_rng(123)
    n = 40
    x = rng.standard_normal(n)
    eta = 2.5 * x
    p = 1.0 / (1.0 + np.exp(-eta))
    y = rng.binomial(1, p)
    L = np.eye(n)
    opts = SolverOptions(maxiter=8, grad_tol=0.2, tol=5e-3, use_newton=True)
    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)
    assert abs(res.beta) > 1.0
    assert res.max_grad < 1.0
    assert np.isfinite(res.se_beta)


def _gen_identity_case(family: str, n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    u = rng.normal(scale=0.05, size=n)
    eta = 0.0 * x + u
    if family == "bernoulli":
        p = 1.0 / (1.0 + np.exp(-eta))
        y = rng.binomial(1, p)
    else:
        rate = np.exp(eta)
        y = rng.poisson(rate)
    L = np.eye(n)
    return x, y, L


def _gen_separation_case(n: int = 60, seed: int = 1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = (x > 0).astype(int)  # perfect separation by sign
    L = np.eye(n)
    return x, y, L


def test_identity_case_beta_near_zero():
    opts = SolverOptions(maxiter=10, grad_tol=0.2, tol=5e-3, use_newton=False)
    for fam in ("bernoulli", "poisson"):
        x, y, L = _gen_identity_case(fam)
        res = fit_glmm_laplace(x, y, L, family=fam, options=opts)
        assert abs(res.beta) < 0.5
        assert np.isfinite(res.se_beta)
        assert np.isfinite(res.beta_ci_low) or np.isnan(res.beta_ci_low)


def test_perfect_separation_keeps_beta_finite():
    x, y, L = _gen_separation_case()
    opts = SolverOptions(
        maxiter=10, grad_tol=0.2, tol=5e-3, ridge_lambda=0.25, use_newton=False
    )
    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)
    assert np.isfinite(res.beta)
    assert abs(res.beta) < 50.0
    assert "firth" in res.message
    assert np.isfinite(res.odds_ratio) or np.isnan(res.odds_ratio)


def test_tiny_n_branch_returns_finite():
    rng = np.random.default_rng(0)
    n = 6
    L = np.eye(n)
    x = rng.integers(0, 2, size=n)
    y = rng.integers(0, 2, size=n)
    opts = SolverOptions(
        compact_if_neff_lt=10,
        ridge_lambda=0.5,
        maxiter=8,
        tol=5e-3,
        grad_tol=0.2,
        use_newton=False,
    )
    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)
    assert np.isfinite(res.beta)
    assert np.isfinite(res.z_beta)


def test_assemble_design_matrix_includes_busco():
    x = np.array([0, 1, 0], dtype=float)
    busco = np.array([50.0, 60.0, 70.0])
    x_out, cov = assemble_design_matrix(x, busco_completeness=busco)
    assert cov.shape == (3, 1)
    assert np.allclose(cov[:, 0], busco)
    assert np.allclose(x_out, x)


def test_bridge_weights_disable_when_perfect_r2():
    y = np.array([1.0, 1.0, 1.0])
    cov = np.eye(3)
    w = get_bridge_weights(y, cov, r2_disable=0.5)
    assert np.allclose(w, np.ones_like(y))


def test_firth_refit_reduces_separation_bias():
    x, y, L = _gen_separation_case(n=40)
    opts_no = SolverOptions(
        maxiter=12, grad_tol=0.2, tol=5e-3, use_newton=False, use_firth=False
    )
    res_no = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts_no)
    opts_yes = SolverOptions(
        maxiter=12, grad_tol=0.2, tol=5e-3, use_newton=False, use_firth=True
    )
    res_yes = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts_yes)
    assert np.isfinite(res_no.beta) and np.isfinite(res_yes.beta)
    assert abs(res_yes.beta) <= abs(res_no.beta) + 1e-6
    assert "firth_refit" in res_yes.message


def test_firth_padded_design_matches_compact_masked_refit():
    x = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0])
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    cov = np.column_stack([np.linspace(0.0, 1.0, x.size)])
    mask = np.array([1, 1, 0, 1, 1, 1], dtype=float)
    offset = np.zeros_like(x)
    weights = np.linspace(0.7, 1.3, x.size)
    beta0 = np.zeros(3)

    compact = _run_firth_refit(
        FirthRunRequest(
            x=x,
            y=y,
            covariates=cov,
            offset=offset,
            weights=weights,
            mask=mask,
            beta_init=beta0,
            opts=SolverOptions(firth_padded_design=False, firth_max_iter=60),
        )
    )
    padded = _run_firth_refit(
        FirthRunRequest(
            x=x,
            y=y,
            covariates=cov,
            offset=offset,
            weights=weights,
            mask=mask,
            beta_init=beta0,
            opts=SolverOptions(firth_padded_design=True, firth_max_iter=60),
        )
    )

    assert compact and padded
    np.testing.assert_allclose(padded["beta"], compact["beta"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(padded["cov"], compact["cov"], rtol=1e-5, atol=1e-5)


def test_firth_auto_skips_easy_case_and_triggers_on_separation():
    rng = np.random.default_rng(5)
    n = 80
    x = rng.standard_normal(n)
    y = rng.binomial(1, 0.5, size=n)
    L = np.eye(n)
    opts_easy = SolverOptions(
        maxiter=20,
        pql_iterations=1,
        use_newton=False,
        use_firth=True,
        firth_policy="auto",
        grad_tol=10.0,
    )
    easy = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts_easy)
    assert "firth_skipped_auto" in easy.message

    x_sep, y_sep, L_sep = _gen_separation_case(n=40)
    opts_sep = SolverOptions(
        maxiter=12,
        pql_iterations=1,
        use_newton=False,
        use_firth=True,
        firth_policy="auto",
        firth_max_iter=60,
    )
    separated = fit_glmm_laplace(
        x_sep, y_sep, L_sep, family="bernoulli", options=opts_sep
    )
    assert "firth_refit" in separated.message


def test_pql_newton_hessian_reuse_matches_legacy_step_path():
    rng = np.random.default_rng(8)
    n = 24
    x = rng.standard_normal(n)
    p = 1.0 / (1.0 + np.exp(-(0.1 + 0.4 * x)))
    y = rng.binomial(1, p, size=n)
    L = np.eye(n)
    base = dict(
        maxiter=8,
        pql_iterations=1,
        use_newton=True,
        use_firth=False,
        grad_tol=0.2,
    )

    reused = fit_glmm_laplace(
        x,
        y,
        L,
        family="bernoulli",
        options=SolverOptions(**base, pql_reuse_newton_hessian=True),
    )
    legacy = fit_glmm_laplace(
        x,
        y,
        L,
        family="bernoulli",
        options=SolverOptions(**base, pql_reuse_newton_hessian=False),
    )

    np.testing.assert_allclose(reused.beta, legacy.beta, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(reused.z_beta, legacy.z_beta, rtol=1e-6, atol=1e-6)
