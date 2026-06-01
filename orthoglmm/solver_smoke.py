"""Small compatibility helpers for solver smoke tests and padding workflows."""

from __future__ import annotations

import numpy as np

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_types import SolverOptions, SolverResult


def pad_to_length(
    arr: np.ndarray, target_len: int, fill_value: float = 0.0
) -> np.ndarray:
    """Pad a 1-D array to a fixed length (helper for masking workflows)."""

    arr = np.asarray(arr)
    if arr.shape[0] > target_len:
        raise ValueError("Cannot pad: array longer than target_len")
    if arr.shape[0] == target_len:
        return arr
    pad_width = target_len - arr.shape[0]
    return np.concatenate([arr, np.full(pad_width, fill_value, dtype=arr.dtype)])


def simple_smoke_test(rng: np.random.Generator | None = None) -> dict:
    """Run a tiny deterministic smoke test for both Bernoulli and Poisson modes."""

    rng = rng or np.random.default_rng(0)
    out: dict[str, SolverResult] = {}
    for family in ("bernoulli", "poisson"):
        n = 50
        x = rng.standard_normal(n)
        true_beta = 2.0 if family == "bernoulli" else 0.8
        u = rng.normal(scale=0.2, size=n)
        eta = 0.1 + true_beta * x + u
        if family == "bernoulli":
            p = 1.0 / (1.0 + np.exp(-eta))
            y = rng.binomial(1, p)
        else:
            rate = np.exp(eta)
            y = rng.poisson(rate)
        L = np.eye(n)
        res = fit_glmm_laplace(
            x,
            y,
            L,
            family=family,
            options=SolverOptions(maxiter=5, grad_tol=0.1, tol=1e-3, use_newton=False),
        )
        out[family] = res
    return out
