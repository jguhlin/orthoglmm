"""Compatibility facade for the modular OrthoGLMM solver implementation.

New code should import implementation helpers from their focused modules
(`solver_core`, `solver_robust`, `solver_pql`, etc.). This module preserves the
historical `orthoglmm.solver` import surface while avoiding eager imports of all
JAX-heavy solver paths.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Literal

Family = Literal["bernoulli", "poisson"]

_EXPORTS: dict[str, tuple[str, str]] = {
    "fit_glmm_laplace": ("orthoglmm.solver_core", "fit_glmm_laplace"),
    "ElasticPhyloKernel": ("orthoglmm.solver_elastic", "ElasticPhyloKernel"),
    "fit_glmm_laplace_elastic": (
        "orthoglmm.solver_elastic",
        "fit_glmm_laplace_elastic",
    ),
    "solve_glmm_robust": ("orthoglmm.solver_robust", "solve_glmm_robust"),
    "run_null_permutations": ("orthoglmm.solver_robust", "run_null_permutations"),
    "solve_ridge_fallback": ("orthoglmm.solver_fallback", "solve_ridge_fallback"),
    "SolverOptions": ("orthoglmm.solver_types", "SolverOptions"),
    "SolverResult": ("orthoglmm.solver_types", "SolverResult"),
    "ElasticSolverResult": ("orthoglmm.solver_types", "ElasticSolverResult"),
    "assemble_design_matrix": ("orthoglmm.solver_utils", "assemble_design_matrix"),
    "calculate_neff_from_cov": ("orthoglmm.solver_utils", "calculate_neff_from_cov"),
    "find_optimal_rho": ("orthoglmm.solver_utils", "find_optimal_rho"),
    "get_bridge_weights": ("orthoglmm.solver_utils", "get_bridge_weights"),
    "pad_to_length": ("orthoglmm.solver_smoke", "pad_to_length"),
    "simple_smoke_test": ("orthoglmm.solver_smoke", "simple_smoke_test"),
    "covariance_to_correlation": (
        "orthoglmm.statistics",
        "covariance_to_correlation",
    ),
    "rank_inverse_normal": ("orthoglmm.statistics", "rank_inverse_normal"),
    "_BRIDGE_INVERSE_CACHE": ("orthoglmm.solver_utils", "_BRIDGE_INVERSE_CACHE"),
    "_PHYLO_FACTOR_CACHE": ("orthoglmm.solver_robust", "_PHYLO_FACTOR_CACHE"),
    "_array_content_cache_key": (
        "orthoglmm.solver_utils",
        "_array_content_cache_key",
    ),
    "_build_firth_design": ("orthoglmm.solver_firth", "_build_firth_design"),
    "_cached_blended_covariance": (
        "orthoglmm.solver_robust",
        "_cached_blended_covariance",
    ),
    "_cached_cholesky_for_solver": (
        "orthoglmm.solver_robust",
        "_cached_cholesky_for_solver",
    ),
    "_calculate_neff_from_cholesky": (
        "orthoglmm.solver_utils",
        "_calculate_neff_from_cholesky",
    ),
    "_ci_from_beta": ("orthoglmm.solver_types", "_ci_from_beta"),
    "_firth_cov_dynamic": ("orthoglmm.solver_firth", "_firth_cov_dynamic"),
    "_firth_loss": ("orthoglmm.solver_firth", "_firth_loss"),
    "_firth_loss_dynamic": ("orthoglmm.solver_firth", "_firth_loss_dynamic"),
    "_firth_newton_step_dynamic": (
        "orthoglmm.solver_firth",
        "_firth_newton_step_dynamic",
    ),
    "_grad_hess_metrics": ("orthoglmm.solver_pql", "_grad_hess_metrics"),
    "_linear_predictor": ("orthoglmm.solver_pql", "_linear_predictor"),
    "_log_likelihood": ("orthoglmm.solver_pql", "_log_likelihood"),
    "_pad_inputs_for_solver": ("orthoglmm.solver_utils", "_pad_inputs_for_solver"),
    "_pql_grad_hess_dynamic": (
        "orthoglmm.solver_pql",
        "_pql_grad_hess_dynamic",
    ),
    "_pql_loss": ("orthoglmm.solver_pql", "_pql_loss"),
    "_pql_loss_dynamic": ("orthoglmm.solver_pql", "_pql_loss_dynamic"),
    "_pql_newton_step_dynamic": (
        "orthoglmm.solver_pql",
        "_pql_newton_step_dynamic",
    ),
    "_ridge_logistic_beta_se": (
        "orthoglmm.solver_fallback",
        "_ridge_logistic_beta_se",
    ),
    "_run_firth_refit": ("orthoglmm.solver_firth", "_run_firth_refit"),
    "_safe_covariates": ("orthoglmm.solver_utils", "_safe_covariates"),
    "_safe_mask": ("orthoglmm.solver_utils", "_safe_mask"),
    "_safe_offset": ("orthoglmm.solver_utils", "_safe_offset"),
    "_safe_weights": ("orthoglmm.solver_utils", "_safe_weights"),
    "_solve_firth": ("orthoglmm.solver_firth", "_solve_firth"),
    "_solve_firth_dynamic": ("orthoglmm.solver_firth", "_solve_firth_dynamic"),
    "_warm_start": ("orthoglmm.solver_fallback", "_warm_start"),
    "_zscore": ("orthoglmm.solver_utils", "_zscore"),
}

__all__ = sorted([*_EXPORTS.keys(), "Family"])


def __getattr__(name: str) -> Any:
    if name == "Array":
        import jax

        value = jax.Array
    elif name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_EXPORTS.keys(), "Array"])
