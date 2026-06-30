"""Shared row-level solver execution for ridge-style genome scans."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from orthoglmm.feature_matrix import mode_specs_for_feature
from orthoglmm.solver_config import is_screen_backend
from orthoglmm.solver_output import solver_result_row
from orthoglmm.solver_robust import solve_glmm_robust
from orthoglmm.solver_screen import solve_reverse_score
from orthoglmm.solver_types import SolverOptions
from orthoglmm.solver_utils import assemble_design_matrix


EXACT_RESPONSE_RESULT_CACHE: dict[tuple[object, ...], tuple[dict, dict]] = {}
_MAX_EXACT_RESPONSE_CACHE_SIZE = 20000


def use_pc_fallback(
    prep: dict,
    neff_threshold: float,
    *,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
) -> bool:
    """Decide whether to switch to PC covariates based on effective sample size."""

    pcs = prep.get("pc_covariates", None)
    if pcs is None or pcs.size <= 0:
        return False
    if str(solver_backend) in {"pc_ridge", "pc_score", "reverse_score"}:
        return True
    if str(solver_backend) == "auto" and int(max_pql_dim) > 0:
        n = len(prep.get("phenotype", []))
        if n + 3 + int(getattr(pcs, "shape", [0, 0])[1]) > int(max_pql_dim):
            return True
    return bool(
        pcs is not None and pcs.size > 0 and prep.get("n_eff", np.nan) < neff_threshold
    )


def solver_covariates_and_weights(
    prep: dict, use_pc: bool, solver_backend: str = "auto"
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return fixed covariates and bridge weights for the selected solver path."""

    pcs = prep.get("pc_covariates", None)
    base_covs = prep.get("covariates")
    if str(solver_backend) in {"pc_score", "reverse_score"}:
        if pcs is not None and getattr(pcs, "size", 0) > 0:
            extra_covs = pcs if base_covs is None else np.column_stack([base_covs, pcs])
        else:
            extra_covs = base_covs
        return extra_covs, None

    extra_covs = pcs if use_pc else base_covs
    if use_pc and base_covs is not None:
        extra_covs = np.column_stack([base_covs, pcs])
    weights_used = None if use_pc else prep.get("bridge_weights")
    return extra_covs, weights_used


def exact_response_cache_key(
    *,
    y_vec: np.ndarray,
    prep: dict,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
) -> tuple[object, ...]:
    y_arr = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    return (
        y_arr.shape,
        y_arr.tobytes(),
        id(prep.get("phenotype")),
        id(prep.get("phylo_cov")),
        id(prep.get("busco")),
        id(prep.get("covariates")),
        id(prep.get("pc_covariates")),
        id(prep.get("bridge_weights")),
        str(family),
        round(float(ridge_lambda), 12),
        round(float(neff_threshold), 12),
        round(float(rho), 12),
        int(pad_target),
        bool(use_pc),
        str(solver_backend),
        int(max_pql_dim),
        int(pql_iterations),
        int(solver_maxiter),
        str(firth_policy),
        int(firth_max_iter),
        round(float(firth_tol), 12),
    )


def solver_pad_target(prep: dict, pad_length: int | None) -> int:
    """Resolve JAX pad length while keeping shape stable by default."""

    if pad_length and pad_length > 0:
        return int(pad_length)
    return int(len(prep["phenotype"]))


def _solver_options(
    *,
    ridge_lambda: float,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
) -> SolverOptions:
    return SolverOptions(
        ridge_lambda=ridge_lambda,
        max_pql_dim=int(max_pql_dim),
        solver_backend=str(solver_backend),
        pql_iterations=int(pql_iterations),
        maxiter=int(solver_maxiter),
        firth_policy=str(firth_policy),
        use_firth=str(firth_policy).lower() != "never",
        firth_max_iter=int(firth_max_iter),
        firth_tol=float(firth_tol),
    )


def solve_response_pair(
    *,
    x_pheno: np.ndarray,
    y_vec: np.ndarray,
    phylo_cov: np.ndarray,
    covariates: np.ndarray | None,
    weights_used: np.ndarray | None,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
) -> tuple[dict, dict]:
    """Run weighted and unweighted versions of one response model."""

    y_arr = np.asarray(y_vec, float)
    if str(solver_backend) in {"reverse_score", "pc_score"}:
        res_w = solve_reverse_score(
            x_pheno,
            y_arr,
            covariates=covariates,
            sample_weight=weights_used,
            ridge_lambda=ridge_lambda,
            feature_family=family,
        )
        if use_pc:
            return res_w, res_w
        res_uw = solve_reverse_score(
            x_pheno,
            y_arr,
            covariates=covariates,
            sample_weight=None,
            ridge_lambda=ridge_lambda,
            feature_family=family,
        )
        return res_w, res_uw

    options = _solver_options(
        ridge_lambda=ridge_lambda,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
    )
    res_w = solver_func(
        x_pheno,
        y_arr,
        phylo_cov,
        covariates=covariates,
        weights=weights_used,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho_blend=rho,
        pad_to_n=pad_target,
        solver_backend=solver_backend,
        options=options,
    )

    if use_pc:
        return res_w, res_w

    res_uw = solver_func(
        x_pheno,
        y_arr,
        phylo_cov,
        covariates=covariates,
        weights=None,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho_blend=rho,
        pad_to_n=pad_target,
        solver_backend=solver_backend,
        options=options,
    )
    return res_w, res_uw


def _cache_key_for_response(
    *,
    y_vec: np.ndarray,
    prep: dict,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
    solver_func,
) -> tuple[object, ...] | None:
    if solver_func is not solve_glmm_robust or is_screen_backend(solver_backend):
        return None
    return exact_response_cache_key(
        y_vec=y_vec,
        prep=prep,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho=rho,
        pad_target=pad_target,
        use_pc=use_pc,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
    )


def _solve_cached_response_pair(
    *,
    x_pheno: np.ndarray,
    y_vec: np.ndarray,
    prep: dict,
    covariates: np.ndarray | None,
    weights_used: np.ndarray | None,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
    solver_func,
) -> tuple[dict, dict]:
    cache_key = _cache_key_for_response(
        y_vec=y_vec,
        prep=prep,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho=rho,
        pad_target=pad_target,
        use_pc=use_pc,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
        solver_func=solver_func,
    )
    cached = EXACT_RESPONSE_RESULT_CACHE.get(cache_key) if cache_key else None
    if cached is not None:
        return dict(cached[0]), dict(cached[1])

    res_w, res_uw = solve_response_pair(
        x_pheno=x_pheno,
        y_vec=y_vec,
        phylo_cov=prep["phylo_cov"],
        covariates=covariates,
        weights_used=weights_used,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho=rho,
        pad_target=pad_target,
        use_pc=use_pc,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
        solver_func=solver_func,
    )
    if cache_key is not None:
        if len(EXACT_RESPONSE_RESULT_CACHE) > _MAX_EXACT_RESPONSE_CACHE_SIZE:
            EXACT_RESPONSE_RESULT_CACHE.clear()
        EXACT_RESPONSE_RESULT_CACHE[cache_key] = (dict(res_w), dict(res_uw))
    return res_w, res_uw


def _solver_context(
    *,
    prep: dict,
    neff_threshold: float,
    pad_length: int | None,
    solver_backend: str,
    max_pql_dim: int,
) -> tuple[bool, np.ndarray | None, np.ndarray, np.ndarray | None, int]:
    use_pc = use_pc_fallback(
        prep,
        neff_threshold,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )
    extra_covs, weights_used = solver_covariates_and_weights(
        prep, use_pc, solver_backend
    )
    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )
    pad_target = solver_pad_target(prep, pad_length)
    return use_pc, weights_used, x_pheno, covs, pad_target


def _solve_response_specs(
    *,
    orthogroup_id: str,
    specs: Iterable[tuple[str, np.ndarray, str]],
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    predictor_source: str,
    feature_metadata: dict | None,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
    solver_func,
) -> list[dict]:
    use_pc, weights_used, x_pheno, covs, pad_target = _solver_context(
        prep=prep,
        neff_threshold=neff_threshold,
        pad_length=pad_length,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )
    rows = []
    for test_mode, y_vec, family in specs:
        res_w, res_uw = _solve_cached_response_pair(
            x_pheno=x_pheno,
            y_vec=y_vec,
            prep=prep,
            covariates=covs,
            weights_used=weights_used,
            family=family,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            rho=rho,
            pad_target=pad_target,
            use_pc=use_pc,
            solver_backend=solver_backend,
            max_pql_dim=max_pql_dim,
            pql_iterations=pql_iterations,
            solver_maxiter=solver_maxiter,
            firth_policy=firth_policy,
            firth_max_iter=firth_max_iter,
            firth_tol=firth_tol,
            solver_func=solver_func,
        )
        rows.append(
            solver_result_row(
                orthogroup_id=orthogroup_id,
                test_mode=test_mode,
                predictor_source=predictor_source,
                use_pc=use_pc,
                weights_used=weights_used,
                res_w=res_w,
                res_uw=res_uw,
                feature_metadata=feature_metadata,
                response=y_vec,
                phenotype=prep["phenotype"],
                family=family,
                neff_threshold=neff_threshold,
            )
        )
    return rows


def solve_for_predictors(
    *,
    orthogroup_id: str,
    predictors: tuple[np.ndarray, np.ndarray],
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    predictor_source: str,
    feature_metadata: dict | None = None,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
) -> list[dict]:
    """Run ridge models for a single (presence, copy) predictor pair."""

    x_presence, x_copynumber = predictors
    return _solve_response_specs(
        orthogroup_id=orthogroup_id,
        specs=(
            ("presence_absence", x_presence, "bernoulli"),
            ("copy_number", x_copynumber, "poisson"),
        ),
        prep=prep,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho=rho,
        pad_length=pad_length,
        predictor_source=predictor_source,
        feature_metadata=feature_metadata,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
        solver_func=solver_func,
    )


def solve_for_feature_row(
    *,
    feature_id: str,
    counts_row: np.ndarray,
    feature_metadata: dict,
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    predictor_source: str,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
) -> list[dict]:
    """Run ridge models for the mode family implied by a feature row."""

    feature_type = str(feature_metadata.get("feature_type", "orthogroup"))
    return _solve_response_specs(
        orthogroup_id=feature_id,
        specs=mode_specs_for_feature(counts_row, feature_type),
        prep=prep,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho=rho,
        pad_length=pad_length,
        predictor_source=predictor_source,
        feature_metadata=feature_metadata,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
        pql_iterations=pql_iterations,
        solver_maxiter=solver_maxiter,
        firth_policy=firth_policy,
        firth_max_iter=firth_max_iter,
        firth_tol=firth_tol,
        solver_func=solver_func,
    )
