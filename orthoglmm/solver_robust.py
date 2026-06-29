"""Robust tiered solver wrapper and null-permutation helpers."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

import jax
import jax.random as jr

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from orthoglmm.solver_core import fit_glmm_laplace
from orthoglmm.solver_fallback import _ridge_logistic_beta_se, solve_ridge_fallback
from orthoglmm.solver_types import SolverOptions
from orthoglmm.solver_utils import (
    _array_content_cache_key,
    _pad_inputs_for_solver,
    calculate_neff_from_cov,
)
from orthoglmm.statistics import covariance_to_correlation, rank_inverse_normal

Family = Literal["bernoulli", "poisson"]

_PHYLO_FACTOR_CACHE: dict[tuple, tuple[np.ndarray, float, np.ndarray | None]] = {}


def _failed_solver_result(
    error: str,
    *,
    family_fit: str,
    n_input_observations: int,
    n_solver_observations: int,
    n_solver_dropped_nonfinite: int = 0,
) -> dict:
    return {
        "beta": float("nan"),
        "se_beta": float("nan"),
        "z_beta": float("nan"),
        "wald_p": float("nan"),
        "p_value": float("nan"),
        "sigma_phylo": float("nan"),
        "converged": False,
        "success": False,
        "max_grad": float("nan"),
        "n_iter": 0,
        "fun": float("nan"),
        "hessian_ok": False,
        "method": "invalid_solver_inputs",
        "note": error,
        "error": error,
        "n_eff": float("nan"),
        "rho_blend": float("nan"),
        "rho_used": float("nan"),
        "solver_method": "none",
        "solver_iterations": 0,
        "solver_condition": "invalid_inputs",
        "family_fit": family_fit,
        "n_input_observations": int(n_input_observations),
        "n_solver_observations": int(n_solver_observations),
        "n_solver_dropped_nonfinite": int(n_solver_dropped_nonfinite),
    }


def _finite_solver_inputs(
    x_vec: np.ndarray,
    y_vec: np.ndarray,
    P_cov: np.ndarray,
    offset: Optional[np.ndarray],
    covariates: Optional[np.ndarray],
    weights: Optional[np.ndarray],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    dict,
]:
    n_input = int(y_vec.shape[0])
    if x_vec.shape[0] != n_input:
        raise ValueError(f"x_pheno length {x_vec.shape[0]} != y length {n_input}")
    P_arr = np.asarray(P_cov, dtype=np.float64)
    if P_arr.shape != (n_input, n_input):
        raise ValueError(f"P_cov shape {P_arr.shape} does not match n={n_input}")

    mask = np.isfinite(x_vec) & np.isfinite(y_vec)
    mask &= np.all(np.isfinite(P_arr), axis=1) & np.all(np.isfinite(P_arr), axis=0)

    off_arr = None
    if offset is not None:
        off_arr = np.asarray(offset, dtype=np.float64).reshape(-1)
        if off_arr.shape[0] != n_input:
            raise ValueError(
                f"offset length {off_arr.shape[0]} does not match n={n_input}"
            )
        mask &= np.isfinite(off_arr)

    cov_arr = None
    if covariates is not None:
        cov_arr = np.asarray(covariates, dtype=np.float64)
        if cov_arr.ndim == 1:
            cov_arr = cov_arr.reshape(-1, 1)
        if cov_arr.shape[0] != n_input:
            raise ValueError(
                f"covariates shape {cov_arr.shape} does not match n={n_input}"
            )
        mask &= np.all(np.isfinite(cov_arr), axis=1)

    weights_arr = None
    if weights is not None:
        weights_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weights_arr.shape[0] != n_input:
            raise ValueError(
                f"weights length {weights_arr.shape[0]} does not match n={n_input}"
            )
        mask &= np.isfinite(weights_arr)

    diag = {
        "n_input_observations": n_input,
        "n_solver_observations": int(np.sum(mask)),
        "n_solver_dropped_nonfinite": int(n_input - np.sum(mask)),
    }
    if np.all(mask):
        return x_vec, y_vec, P_arr, off_arr, cov_arr, weights_arr, diag
    return (
        x_vec[mask],
        y_vec[mask],
        P_arr[np.ix_(mask, mask)],
        None if off_arr is None else off_arr[mask],
        None if cov_arr is None else cov_arr[mask],
        None if weights_arr is None else weights_arr[mask],
        diag,
    )


def _attach_input_diagnostics(res: dict, input_diag: dict) -> dict:
    for key, value in input_diag.items():
        res[key] = value
    return res


def _cached_blended_covariance(
    P_cov: np.ndarray,
    rho_blend: float,
    family_used: Family,
) -> tuple[np.ndarray, float, tuple]:
    """Return blended covariance and n_eff, caching repeated null-solver work."""

    P_base, P_key = _array_content_cache_key(P_cov)
    key = (
        "blend",
        P_key,
        round(float(rho_blend), 12),
        str(family_used),
    )
    cached = _PHYLO_FACTOR_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], key

    if rho_blend > 0.0:
        P_blend = (1.0 - rho_blend) * P_base + rho_blend * np.eye(P_base.shape[0])
    else:
        P_blend = P_base
    if family_used == "gaussian":
        P_blend = covariance_to_correlation(P_blend)
    n_eff = calculate_neff_from_cov(P_blend)
    _PHYLO_FACTOR_CACHE[key] = (P_blend, n_eff, None)
    return P_blend, n_eff, key


def _cached_cholesky_for_solver(P_pad: np.ndarray, blend_key: tuple) -> np.ndarray:
    """Return Cholesky factor for a padded covariance matrix."""

    key = ("chol", blend_key, P_pad.shape)
    cached = _PHYLO_FACTOR_CACHE.get(key)
    if cached is not None and cached[2] is not None:
        return cached[2]
    L = np.linalg.cholesky(np.asarray(P_pad, float) + 1e-6 * np.eye(P_pad.shape[0]))
    _PHYLO_FACTOR_CACHE[key] = (P_pad, float("nan"), L)
    return L


def solve_glmm_robust(
    x_pheno: np.ndarray,
    y: np.ndarray,
    P_cov: np.ndarray,
    *,
    offset: Optional[np.ndarray] = None,
    covariates: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    family: Family = "bernoulli",
    ridge_lambda: float = 0.25,
    neff_threshold: float = 15.0,
    max_iter: int | None = None,
    options: SolverOptions | None = None,
    rho_blend: float = 0.0,
    pad_to_n: Optional[int] = None,
    solver_backend: str = "auto",
) -> dict:
    """Tiered solver: try full phylogenetic PQL, fall back to ridge GLM."""

    opts = options or SolverOptions(ridge_lambda=ridge_lambda)
    solver_backend = str(solver_backend or getattr(opts, "solver_backend", "auto"))
    if solver_backend not in {"auto", "exact_pql", "pc_ridge", "ridge"}:
        raise ValueError(f"Unsupported solver_backend: {solver_backend}")
    opts.solver_backend = solver_backend
    ridge_lambda = opts.ridge_lambda
    if max_iter is not None:
        opts.maxiter = int(max_iter)

    x_vec = np.asarray(x_pheno, dtype=np.float64).reshape(-1)
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
    x_vec, y_vec, P_cov, offset, covariates, weights, input_diag = (
        _finite_solver_inputs(x_vec, y_vec, P_cov, offset, covariates, weights)
    )
    if y_vec.size < 3:
        return _failed_solver_result(
            "fewer than three finite observations after filtering",
            family_fit=family,
            **input_diag,
        )
    response_transform = None
    if family == "poisson" and bool(getattr(opts, "use_rint_poisson", True)):
        y_vec = rank_inverse_normal(y_vec)
        response_transform = "rank_inverse_normal"

    family_used = family
    if response_transform and family == "poisson":
        family_used = "gaussian"
    if family_used == "bernoulli" and np.unique(y_vec[np.isfinite(y_vec)]).size < 2:
        return _failed_solver_result(
            "bernoulli response has fewer than two classes after filtering",
            family_fit=family_used,
            **input_diag,
        )

    rho_blend = float(max(0.0, min(1.0, rho_blend)))
    n_raw = int(y_vec.shape[0])
    n_cov = (
        0 if covariates is None else np.asarray(covariates).reshape(n_raw, -1).shape[1]
    )
    pad_n = n_raw if pad_to_n is None else max(n_raw, int(pad_to_n))
    pql_dim_est = int(pad_n + 3 + n_cov)
    max_pql_dim = int(getattr(opts, "max_pql_dim", 0) or 0)

    if solver_backend == "ridge":
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": float("nan"),
                "method": "fallback_ridge_backend",
                "note": "solver_backend=ridge; using non-phylogenetic ridge GLM.",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "backend_ridge",
                "family_fit": family_used,
                "pql_dim": pql_dim_est,
                "max_pql_dim": max_pql_dim,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return _attach_input_diagnostics(res, input_diag)

    if solver_backend == "pc_ridge" or (
        solver_backend == "auto" and max_pql_dim > 0 and pql_dim_est > max_pql_dim
    ):
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        condition = (
            "backend_pc_ridge" if solver_backend == "pc_ridge" else "large_n_pc_ridge"
        )
        res.update(
            {
                "n_eff": float("nan"),
                "method": "fallback_pc_ridge_large_n",
                "note": (
                    f"PQL parameter dimension {pql_dim_est} exceeds max_pql_dim={max_pql_dim}; "
                    "using calibrated scalable ridge/PC backend."
                ),
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "pc_ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": condition,
                "family_fit": family_used,
                "pql_dim": pql_dim_est,
                "max_pql_dim": max_pql_dim,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return _attach_input_diagnostics(res, input_diag)

    if solver_backend == "exact_pql" and max_pql_dim > 0 and pql_dim_est > max_pql_dim:
        raise ValueError(
            f"solver_backend=exact_pql requires pql_dim={pql_dim_est}, "
            f"which exceeds max_pql_dim={max_pql_dim}; raise max_pql_dim explicitly "
            "or use solver_backend=auto/pc_ridge."
        )

    P_blend, n_eff, blend_cache_key = _cached_blended_covariance(
        P_cov, rho_blend, family_used
    )

    if rho_blend >= 0.85:
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": float(len(y_vec)),
                "method": "fallback_ridge_high_rho",
                "note": f"rho_blend={rho_blend:.2f} >= 0.85; using ridge GLM (no random effect).",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "high_rho",
                "family_fit": family_used,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return _attach_input_diagnostics(res, input_diag)

    if np.isfinite(n_eff) and n_eff < neff_threshold:
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": n_eff,
                "method": "fallback_ridge_low_neff",
                "note": f"Low n_eff={n_eff:.2f} < {neff_threshold}; rho_blend={rho_blend}",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "low_neff",
                "family_fit": family_used,
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return _attach_input_diagnostics(res, input_diag)

    failure_reason = "unknown"
    x_pad, y_pad, P_pad, offset_pad, cov_pad, weights_pad, mask_pad = (
        _pad_inputs_for_solver(
            x_vec,
            y_vec,
            P_blend,
            offset,
            covariates,
            weights,
            pad_to_n,
        )
    )
    pql_dim = int(
        P_pad.shape[0] + 3 + (0 if cov_pad is None else np.asarray(cov_pad).shape[1])
    )
    if int(getattr(opts, "max_pql_dim", 0) or 0) > 0 and pql_dim > int(
        opts.max_pql_dim
    ):
        res = solve_ridge_fallback(
            x_vec,
            y_vec,
            family=family_used,
            ridge_lambda=ridge_lambda,
            covariates=covariates,
            sample_weight=weights,
        )
        res.update(
            {
                "n_eff": n_eff,
                "method": "fallback_ridge_pql_dim_guard",
                "note": f"PQL parameter dimension {pql_dim} exceeds max_pql_dim={opts.max_pql_dim}; using ridge GLM.",
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "solver_method": "ridge",
                "solver_iterations": int(res.get("n_iter", 0)),
                "solver_condition": "pql_dim_guard",
                "family_fit": family_used,
                "pql_dim": pql_dim,
                "max_pql_dim": int(opts.max_pql_dim),
            }
        )
        if response_transform:
            res["transform"] = response_transform
        return _attach_input_diagnostics(res, input_diag)
    try:
        L = _cached_cholesky_for_solver(P_pad, blend_cache_key)
        res_pql = fit_glmm_laplace(
            x_pad,
            y_pad,
            L,
            offset=offset_pad,
            covariates=cov_pad,
            weights=weights_pad,
            mask=mask_pad,
            family=family_used,
            options=opts,
        )

        if res_pql.converged and np.isfinite(res_pql.z_beta):
            firth_used = "firth_refit" in (res_pql.message or "")
            solver_method = (
                "firth"
                if firth_used
                else ("pql_newton" if opts.use_newton else "pql_bfgs")
            )
            out = {
                "beta": res_pql.beta,
                "se_beta": res_pql.se_beta,
                "z_beta": res_pql.z_beta,
                "wald_p": res_pql.wald_p,
                "p_value": res_pql.wald_p,
                "sigma_phylo": res_pql.sigma_phylo,
                "converged": True,
                "success": True,
                "max_grad": res_pql.max_grad,
                "n_iter": res_pql.n_iter,
                "fun": res_pql.fun,
                "hessian_ok": res_pql.hessian_ok,
                "method": "jax_newton" if opts.use_newton else "jax_bfgs",
                "n_eff": n_eff,
                "rho_blend": rho_blend,
                "rho_used": rho_blend,
                "note": None,
                "solver_method": solver_method,
                "solver_iterations": int(res_pql.n_iter),
                "solver_condition": "converged",
                "family_fit": family_used,
            }
            if response_transform:
                out["transform"] = response_transform
            return _attach_input_diagnostics(out, input_diag)
        failure_reason = (
            f"PQL convergence failed: success={res_pql.converged}, max_grad={res_pql.max_grad:.4f}, "
            f"hessian_ok={res_pql.hessian_ok}"
        )
    except Exception as exc:
        failure_reason = f"JAX exception: {exc}"

    res_fb = solve_ridge_fallback(
        x_vec,
        y_vec,
        family=family_used,
        ridge_lambda=ridge_lambda,
        covariates=covariates,
        sample_weight=weights,
    )
    res_fb.update(
        {
            "n_eff": n_eff,
            "note": f"PQL failed or did not converge; {failure_reason}",
            "rho_blend": rho_blend,
            "rho_used": rho_blend,
            "solver_method": "ridge",
            "solver_iterations": int(res_fb.get("n_iter", 0)),
            "solver_condition": "pql_failure",
            "family_fit": family_used,
        }
    )
    if response_transform:
        res_fb["transform"] = response_transform
    return _attach_input_diagnostics(res_fb, input_diag)


def run_null_permutations(
    x_pheno: np.ndarray,
    y: np.ndarray,
    P_cov: np.ndarray,
    *,
    family: Family = "bernoulli",
    ridge_lambda: float = 0.10,
    rho_blend: float = 0.0,
    neff_threshold: float = 15.0,
    n_perms: int = 1000,
    chunk: int = 128,
    seed: int = 0,
    max_iter: int | None = None,
) -> np.ndarray:
    """Compute null permutation z-scores quickly."""

    x = jnp.asarray(x_pheno, dtype=jnp.float64)
    y_arr = jnp.asarray(y, dtype=jnp.float64)

    rho = float(max(0.0, min(1.0, rho_blend)))
    P_blend = (1.0 - rho) * np.asarray(P_cov, float) + rho * np.eye(P_cov.shape[0])
    n_eff = calculate_neff_from_cov(P_blend)
    force_ridge = (rho >= 0.85) or (np.isfinite(n_eff) and n_eff < neff_threshold)

    rng = jr.PRNGKey(seed)
    z_all: list[np.ndarray] = []

    if force_ridge:
        remaining = n_perms
        while remaining > 0:
            batch = min(chunk, remaining)
            rng, sub = jr.split(rng)
            keys = jr.split(sub, batch)
            y_batch = jax.vmap(lambda k: jr.permutation(k, y_arr))(keys)
            beta_b, se_b = jax.vmap(
                lambda yy: _ridge_logistic_beta_se(x, yy, ridge_lambda)
            )(y_batch)
            z_batch = (beta_b / jnp.sqrt(se_b * se_b)).astype(np.float64)
            z_all.append(np.asarray(z_batch))
            remaining -= batch
        return np.concatenate(z_all, axis=0)[:n_perms]

    z_scores = []
    for _ in range(n_perms):
        rng, sub = jr.split(rng)
        y_perm = np.asarray(jr.permutation(sub, y_arr))
        res = solve_glmm_robust(
            np.asarray(x),
            np.asarray(y_perm),
            P_cov,
            family=family,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            max_iter=max_iter,
            rho_blend=rho_blend,
        )
        z_scores.append(float(res.get("z_beta", float("nan"))))
    return np.asarray(z_scores, dtype=float)
