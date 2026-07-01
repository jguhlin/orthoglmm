"""Shared solver result types and scalar result helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from jax.scipy import stats as jstats


@dataclass
class SolverOptions:
    """Configurable knobs for the deterministic solver."""

    ridge_lambda: float = 0.10  # weak Normal prior on covariates/random effects
    maxiter: int = 1000
    tol: float = 1e-3
    grad_tol: float = 1e-2
    hessian_jitter: float = 1e-4
    standardize: bool = False  # z-score continuous predictors
    compact_if_neff_lt: float = (
        0.0  # if >0, slice arrays to observed mask when neff below threshold
    )
    clamp_small_sigma: bool = True  # clamp sigma_phylo toward 0 for tiny neff
    use_newton: bool = True  # toggle newton vs. scipy BFGS
    pql_iterations: int = 3  # >1 enables iterative PQL working-response updates
    focal_ridge_lambda: float = 1e-4  # soft prior on focal beta (bernoulli)
    focal_ridge_lambda_poisson: Optional[float] = (
        1e-5  # minimal prior for RINT/gaussian copy-mode
    )
    use_firth: bool = True  # apply Firth bias correction to Bernoulli fixed effects
    firth_policy: str = "always"  # always, auto, or never
    firth_max_iter: int = 25
    firth_tol: float = 1e-5
    firth_ridge_lambda: float = 1e-4
    firth_padded_design: bool = True
    pql_reuse_newton_hessian: bool = True
    pql_outer_tol: float = 0.0
    use_rint_poisson: bool = True  # variance-stabilize copy-number responses
    max_pql_dim: int = (
        512  # dense Hessian guard: params are roughly n_species + fixed effects + sigma
    )
    solver_backend: str = "auto"


@dataclass
class SolverResult:
    alpha: float
    beta: float
    sigma_phylo: float
    se_beta: float
    z_beta: float
    wald_p: float
    beta_ci_low: float
    beta_ci_high: float
    odds_ratio: float
    odds_ratio_ci_low: float
    odds_ratio_ci_high: float
    neff: float | None
    success: bool
    converged: bool
    max_grad: float
    n_iter: int
    fun: float
    hessian_ok: bool
    message: str


@dataclass
class ElasticSolverResult(SolverResult):
    """Result from elastic solver with additional branch information."""

    branch_scalars: list[float]
    """Learned branch scalars (log scale)."""

    branch_stretch_factors: list[float]
    """Multiplicative stretch factors (exp of scalars)."""

    branch_penalty: float
    """Value of branch penalty term."""

    branch_summary: dict
    """Summary statistics about stretching."""


def _ci_from_beta(
    beta_val: float, se_val: float
) -> tuple[float, float, float, float, float]:
    if not (np.isfinite(beta_val) and np.isfinite(se_val) and se_val > 0):
        return (float("nan"),) * 5
    crit_local = float(jstats.norm.ppf(0.975))
    beta_low = float(beta_val - crit_local * se_val)
    beta_high = float(beta_val + crit_local * se_val)
    or_mid = float(np.exp(beta_val))
    or_low = float(np.exp(beta_low))
    or_high = float(np.exp(beta_high))
    return beta_low, beta_high, or_mid, or_low, or_high


def solver_effect_fields(
    *,
    alpha: float,
    beta: float,
    sigma_phylo: float,
    se_beta: float,
    z_beta: float,
    wald_p: float,
) -> dict[str, float]:
    beta_ci_low, beta_ci_high, odds_ratio, odds_ratio_ci_low, odds_ratio_ci_high = (
        _ci_from_beta(beta, se_beta)
    )
    return {
        "alpha": alpha,
        "beta": beta,
        "sigma_phylo": sigma_phylo,
        "se_beta": se_beta,
        "z_beta": z_beta,
        "wald_p": wald_p,
        "beta_ci_low": beta_ci_low,
        "beta_ci_high": beta_ci_high,
        "odds_ratio": odds_ratio,
        "odds_ratio_ci_low": odds_ratio_ci_low,
        "odds_ratio_ci_high": odds_ratio_ci_high,
    }
