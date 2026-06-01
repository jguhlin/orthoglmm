"""Deterministic GLMM solver for OrthoGLMM (Laplace/PQL).

This module provides the deterministic production solver using
Penalized Quasi-Likelihood (PQL) with a Laplace-style Hessian for Wald
statistics. The implementation follows the design in
"Deterministic GLMM Solver (OrthoGLMM-Laplace)".
"""

from __future__ import annotations

import functools
import types
from typing import Literal, Optional

import numpy as np

import jax
import jax.random as jr

# Float64 is required for the ill-conditioned phylogenetic covariance.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.scipy as jsp
from jax import jit
from jax.scipy import optimize, stats as jstats

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_elastic import ElasticPhyloKernel, fit_glmm_laplace_elastic
from orthoglmm.solver_fallback import (
    _ridge_logistic_beta_se,
    _warm_start,
    solve_ridge_fallback,
)
from orthoglmm.solver_firth import (
    _build_firth_design,
    _firth_cov_dynamic,
    _firth_loss,
    _firth_loss_dynamic,
    _firth_newton_step_dynamic,
    _run_firth_refit,
    _solve_firth,
    _solve_firth_dynamic,
)
from orthoglmm.solver_pql import (
    _grad_hess_metrics,
    _linear_predictor,
    _log_likelihood,
    _pql_grad_hess_dynamic,
    _pql_loss,
    _pql_loss_dynamic,
    _pql_newton_step_dynamic,
)
from orthoglmm.solver_robust import (
    _PHYLO_FACTOR_CACHE,
    _cached_blended_covariance,
    _cached_cholesky_for_solver,
    run_null_permutations,
    solve_glmm_robust,
)
from orthoglmm.solver_types import (
    ElasticSolverResult,
    SolverOptions,
    SolverResult,
    _ci_from_beta,
)
from orthoglmm.solver_utils import (
    _BRIDGE_INVERSE_CACHE,
    _array_content_cache_key,
    _calculate_neff_from_cholesky,
    _pad_inputs_for_solver,
    _safe_covariates,
    _safe_mask,
    _safe_offset,
    _safe_weights,
    _zscore,
    assemble_design_matrix,
    calculate_neff_from_cov,
    find_optimal_rho,
    get_bridge_weights,
)
from orthoglmm.statistics import rank_inverse_normal, covariance_to_correlation

Array = jax.Array
Family = Literal["bernoulli", "poisson"]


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
        # Identity covariance => L = I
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
