from __future__ import annotations

import numpy as np

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_types import SolverOptions


def test_fit_glmm_laplace_direct_core_smoke_path():
    x = np.array([0.0, 0.2, 0.8, 1.0, 0.1, 0.9])
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    L = np.eye(len(x))
    opts = SolverOptions(
        maxiter=8,
        grad_tol=0.3,
        tol=5e-3,
        use_newton=True,
        use_firth=False,
    )

    res = fit_glmm_laplace(x, y, L, family="bernoulli", options=opts)

    assert np.isfinite(res.beta)
    assert np.isfinite(res.z_beta)
    assert 0.0 <= res.wald_p <= 1.0
