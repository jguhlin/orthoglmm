import numpy as np

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_types import SolverOptions


def test_small_n_laplace_returns_finite_beta_and_z():
    rng = np.random.default_rng(123)
    n = 8
    x = rng.standard_normal(n)
    y = rng.integers(0, 2, size=n)
    L = np.eye(n)
    opts = SolverOptions(
        compact_if_neff_lt=10,
        ridge_lambda=0.5,
        maxiter=12,
        tol=5e-3,
        grad_tol=0.2,
        use_newton=False,
    )
    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)
    assert np.isfinite(res.beta)
    assert np.isfinite(res.z_beta)
