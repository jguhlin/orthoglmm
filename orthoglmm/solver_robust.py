"""Robust tiered solver wrapper and null-permutation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

import jax
import jax.random as jr

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from orthoglmm.solver_core import fit_glmm_laplace  # noqa: E402
from orthoglmm.solver_fallback import (  # noqa: E402
    _ridge_logistic_beta_se,
    solve_ridge_fallback,
)
from orthoglmm.solver_types import SolverOptions  # noqa: E402
from orthoglmm.solver_utils import (  # noqa: E402
    SolverPaddingInput,
    _array_content_cache_key,
    _pad_inputs_for_solver,
    calculate_neff_from_cov,
)
from orthoglmm.statistics import (  # noqa: E402
    covariance_to_correlation,
    rank_inverse_normal,
)

Family = Literal["bernoulli", "poisson", "gaussian"]

_PHYLO_FACTOR_CACHE: dict[tuple, tuple[np.ndarray, float, np.ndarray | None]] = {}
_PQL_SOLVER_ERRORS = (
    ArithmeticError,
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    ValueError,
)


@dataclass
class RobustInputs:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None
    input_diag: dict
    family_used: Family
    response_transform: str | None


@dataclass(frozen=True)
class RawSolverInputs:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None


@dataclass(frozen=True)
class RobustPrepareInput:
    x_pheno: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None
    family: Family
    options: SolverOptions


@dataclass(frozen=True)
class FiniteSolverInputs:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None
    diagnostics: dict

    def as_tuple(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        dict,
    ]:
        return (
            self.x,
            self.y,
            self.P_cov,
            self.offset,
            self.covariates,
            self.weights,
            self.diagnostics,
        )

    def __iter__(self):
        return iter(self.as_tuple())


@dataclass(frozen=True)
class FiniteMaskContext:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None
    mask: np.ndarray
    diagnostics: dict


@dataclass
class PaddedPqlInputs:
    x: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray
    covariates: np.ndarray | None
    weights: np.ndarray
    mask: np.ndarray
    pql_dim: int


@dataclass(frozen=True)
class RidgePathRequest:
    robust: RobustInputs
    ridge_lambda: float
    n_eff: float
    method: str
    note: str
    rho_blend: float
    solver_method: str
    solver_condition: str
    extra_fields: dict | None = None


@dataclass(frozen=True)
class PqlSuccessRequest:
    robust: RobustInputs
    result: object
    options: SolverOptions
    n_eff: float
    rho_blend: float


@dataclass(frozen=True)
class PqlFitRequest:
    robust: RobustInputs
    padded: PaddedPqlInputs
    blend_cache_key: tuple
    options: SolverOptions
    n_eff: float
    rho_blend: float


@dataclass(frozen=True)
class PqlOrRidgeRequest:
    context: "RobustSolveContext"
    P_blend: np.ndarray
    n_eff: float
    blend_cache_key: tuple


@dataclass(frozen=True)
class BackendGuardRequest:
    robust: RobustInputs
    solver_backend: str
    ridge_lambda: float
    rho_blend: float
    pql_dim_est: int
    max_pql_dim: int


@dataclass(frozen=True)
class EarlyRidgeRequest:
    robust: RobustInputs
    ridge_lambda: float
    n_eff: float
    neff_threshold: float
    rho_blend: float


@dataclass(frozen=True)
class PaddedDimensionGuardRequest:
    robust: RobustInputs
    ridge_lambda: float
    n_eff: float
    rho_blend: float
    pql_dim: int
    max_pql_dim: int


@dataclass(frozen=True)
class RobustSolveContext:
    robust: RobustInputs
    options: SolverOptions
    solver_backend: str
    ridge_lambda: float
    neff_threshold: float
    rho_blend: float
    pad_to_n: int | None


@dataclass(frozen=True)
class RobustSolveCall:
    x_pheno: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    offset: np.ndarray | None
    covariates: np.ndarray | None
    weights: np.ndarray | None
    family: Family
    ridge_lambda: float
    neff_threshold: float
    max_iter: int | None
    options: SolverOptions | None
    rho_blend: float
    pad_to_n: int | None
    solver_backend: str


@dataclass(frozen=True)
class NullPermutationCall:
    x_pheno: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray
    family: Family
    ridge_lambda: float
    rho_blend: float
    neff_threshold: float
    n_perms: int
    chunk: int
    seed: int
    max_iter: int | None


@dataclass(frozen=True)
class FailedSolverRequest:
    error: str
    family_fit: str
    input_diagnostics: dict
    n_solver_dropped_nonfinite: int = 0


@dataclass(frozen=True)
class SolverOptionsRequest:
    options: SolverOptions | None
    ridge_lambda: float
    max_iter: int | None
    solver_backend: str


@dataclass(frozen=True)
class RequiredSolverArrays:
    x_pheno: np.ndarray
    y: np.ndarray
    P_cov: np.ndarray


def _failed_solver_result(request: FailedSolverRequest) -> dict:
    diagnostics = dict(request.input_diagnostics)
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
        "note": request.error,
        "error": request.error,
        "n_eff": float("nan"),
        "rho_blend": float("nan"),
        "rho_used": float("nan"),
        "solver_method": "none",
        "solver_iterations": 0,
        "solver_condition": "invalid_inputs",
        "family_fit": request.family_fit,
        "n_input_observations": int(diagnostics["n_input_observations"]),
        "n_solver_observations": int(diagnostics["n_solver_observations"]),
        "n_solver_dropped_nonfinite": int(
            diagnostics.get(
                "n_solver_dropped_nonfinite",
                request.n_solver_dropped_nonfinite,
            )
        ),
    }


def _observed_vector(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return arr


def _checked_observation_covariance(P_cov: np.ndarray, n_input: int) -> np.ndarray:
    P_arr = np.asarray(P_cov, dtype=np.float64)
    if P_arr.shape != (n_input, n_input):
        raise ValueError(f"P_cov shape {P_arr.shape} does not match n={n_input}")
    return P_arr


def _optional_observed_vector(
    name: str, values: np.ndarray | None, n_input: int
) -> tuple[np.ndarray | None, np.ndarray]:
    if values is None:
        return None, np.ones(n_input, dtype=bool)
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape[0] != n_input:
        raise ValueError(f"{name} length {arr.shape[0]} does not match n={n_input}")
    return arr, np.isfinite(arr)


def _optional_observed_covariates(
    covariates: np.ndarray | None, n_input: int
) -> tuple[np.ndarray | None, np.ndarray]:
    if covariates is None:
        return None, np.ones(n_input, dtype=bool)
    cov_arr = np.asarray(covariates, dtype=np.float64)
    if cov_arr.ndim == 1:
        cov_arr = cov_arr.reshape(-1, 1)
    if cov_arr.shape[0] != n_input:
        raise ValueError(f"covariates shape {cov_arr.shape} does not match n={n_input}")
    return cov_arr, np.all(np.isfinite(cov_arr), axis=1)


def _finite_input_diagnostics(n_input: int, mask: np.ndarray) -> dict:
    n_solver = int(np.sum(mask))
    return {
        "n_input_observations": n_input,
        "n_solver_observations": n_solver,
        "n_solver_dropped_nonfinite": int(n_input - n_solver),
    }


def _apply_finite_solver_mask(context: FiniteMaskContext) -> FiniteSolverInputs:
    mask = context.mask
    if np.all(mask):
        return FiniteSolverInputs(
            x=context.x,
            y=context.y,
            P_cov=context.P_cov,
            offset=context.offset,
            covariates=context.covariates,
            weights=context.weights,
            diagnostics=context.diagnostics,
        )
    return FiniteSolverInputs(
        x=context.x[mask],
        y=context.y[mask],
        P_cov=context.P_cov[np.ix_(mask, mask)],
        offset=None if context.offset is None else context.offset[mask],
        covariates=None if context.covariates is None else context.covariates[mask],
        weights=None if context.weights is None else context.weights[mask],
        diagnostics=context.diagnostics,
    )


def _finite_solver_inputs(inputs: RawSolverInputs) -> FiniteSolverInputs:
    x_vec = _observed_vector("x_pheno", inputs.x)
    y_vec = _observed_vector("y", inputs.y)
    n_input = int(y_vec.shape[0])
    if x_vec.shape[0] != n_input:
        raise ValueError(f"x_pheno length {x_vec.shape[0]} != y length {n_input}")
    P_arr = _checked_observation_covariance(inputs.P_cov, n_input)

    mask = np.isfinite(x_vec) & np.isfinite(y_vec)
    mask &= np.all(np.isfinite(P_arr), axis=1) & np.all(np.isfinite(P_arr), axis=0)
    offset_arr, offset_mask = _optional_observed_vector(
        "offset", inputs.offset, n_input
    )
    cov_arr, cov_mask = _optional_observed_covariates(inputs.covariates, n_input)
    weights_arr, weights_mask = _optional_observed_vector(
        "weights", inputs.weights, n_input
    )
    mask &= offset_mask & cov_mask & weights_mask

    return _apply_finite_solver_mask(
        FiniteMaskContext(
            x=x_vec,
            y=y_vec,
            P_cov=P_arr,
            offset=offset_arr,
            covariates=cov_arr,
            weights=weights_arr,
            mask=mask,
            diagnostics=_finite_input_diagnostics(n_input, mask),
        )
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


def _configure_solver_options(
    request: SolverOptionsRequest,
) -> tuple[SolverOptions, str, float]:
    opts = request.options or SolverOptions(ridge_lambda=request.ridge_lambda)
    backend = str(request.solver_backend or getattr(opts, "solver_backend", "auto"))
    if backend not in {"auto", "exact_pql", "pc_ridge", "ridge"}:
        raise ValueError(f"Unsupported solver_backend: {backend}")
    opts.solver_backend = backend
    if request.max_iter is not None:
        opts.maxiter = int(request.max_iter)
    return opts, backend, float(opts.ridge_lambda)


def _prepare_robust_inputs(inputs: RobustPrepareInput) -> RobustInputs:
    x_vec = np.asarray(inputs.x_pheno, dtype=np.float64).reshape(-1)
    y_vec = np.asarray(inputs.y, dtype=np.float64).reshape(-1)
    x_vec, y_vec, P_cov, offset, covariates, weights, input_diag = (
        _finite_solver_inputs(
            RawSolverInputs(
                x=x_vec,
                y=y_vec,
                P_cov=inputs.P_cov,
                offset=inputs.offset,
                covariates=inputs.covariates,
                weights=inputs.weights,
            )
        )
    )

    response_transform = None
    family_used = inputs.family
    if inputs.family == "poisson" and bool(
        getattr(inputs.options, "use_rint_poisson", True)
    ):
        y_vec = rank_inverse_normal(y_vec)
        response_transform = "rank_inverse_normal"
        family_used = "gaussian"

    return RobustInputs(
        x=x_vec,
        y=y_vec,
        P_cov=P_cov,
        offset=offset,
        covariates=covariates,
        weights=weights,
        input_diag=input_diag,
        family_used=family_used,
        response_transform=response_transform,
    )


def _pql_dimension(
    n_observations: int, covariates: np.ndarray | None, pad_to_n: int | None
) -> int:
    n_cov = (
        0
        if covariates is None
        else np.asarray(covariates).reshape(n_observations, -1).shape[1]
    )
    pad_n = n_observations if pad_to_n is None else max(n_observations, int(pad_to_n))
    return int(pad_n + 3 + n_cov)


def _ridge_path_result(request: RidgePathRequest) -> dict:
    robust = request.robust
    res = solve_ridge_fallback(
        robust.x,
        robust.y,
        family=robust.family_used,
        ridge_lambda=request.ridge_lambda,
        covariates=robust.covariates,
        sample_weight=robust.weights,
    )
    res.update(
        {
            "n_eff": request.n_eff,
            "method": request.method,
            "note": request.note,
            "rho_blend": request.rho_blend,
            "rho_used": request.rho_blend,
            "solver_method": request.solver_method,
            "solver_iterations": int(res.get("n_iter", 0)),
            "solver_condition": request.solver_condition,
            "family_fit": robust.family_used,
        }
    )
    if request.extra_fields:
        res.update(request.extra_fields)
    if robust.response_transform:
        res["transform"] = robust.response_transform
    return _attach_input_diagnostics(res, robust.input_diag)


def _prepare_padded_pql_inputs(
    robust: RobustInputs,
    P_blend: np.ndarray,
    pad_to_n: int | None,
) -> PaddedPqlInputs:
    x_pad, y_pad, P_pad, offset_pad, cov_pad, weights_pad, mask_pad = (
        _pad_inputs_for_solver(
            SolverPaddingInput(
                x=robust.x,
                y=robust.y,
                P_cov=P_blend,
                offset=robust.offset,
                covariates=robust.covariates,
                weights=robust.weights,
                pad_to_n=pad_to_n,
            )
        )
    )
    pql_dim = int(
        P_pad.shape[0] + 3 + (0 if cov_pad is None else np.asarray(cov_pad).shape[1])
    )
    return PaddedPqlInputs(
        x=x_pad,
        y=y_pad,
        P_cov=P_pad,
        offset=offset_pad,
        covariates=cov_pad,
        weights=weights_pad,
        mask=mask_pad,
        pql_dim=pql_dim,
    )


def _pql_success_result(request: PqlSuccessRequest) -> dict:
    robust = request.robust
    res_pql = request.result
    opts = request.options
    firth_used = "firth_refit" in (res_pql.message or "")
    solver_method = (
        "firth" if firth_used else ("pql_newton" if opts.use_newton else "pql_bfgs")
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
        "n_eff": request.n_eff,
        "rho_blend": request.rho_blend,
        "rho_used": request.rho_blend,
        "note": None,
        "solver_method": solver_method,
        "solver_iterations": int(res_pql.n_iter),
        "solver_condition": "converged",
        "family_fit": robust.family_used,
    }
    if robust.response_transform:
        out["transform"] = robust.response_transform
    return _attach_input_diagnostics(out, robust.input_diag)


def _fit_pql_path(request: PqlFitRequest) -> tuple[dict | None, str]:
    padded = request.padded
    try:
        L = _cached_cholesky_for_solver(padded.P_cov, request.blend_cache_key)
        res_pql = fit_glmm_laplace(
            padded.x,
            padded.y,
            L,
            offset=padded.offset,
            covariates=padded.covariates,
            weights=padded.weights,
            mask=padded.mask,
            family=request.robust.family_used,
            options=request.options,
        )
    except _PQL_SOLVER_ERRORS as exc:
        return None, f"JAX exception: {exc}"

    if res_pql.converged and np.isfinite(res_pql.z_beta):
        return (
            _pql_success_result(
                PqlSuccessRequest(
                    robust=request.robust,
                    result=res_pql,
                    options=request.options,
                    n_eff=request.n_eff,
                    rho_blend=request.rho_blend,
                )
            ),
            "",
        )

    return (
        None,
        f"PQL convergence failed: success={res_pql.converged}, "
        f"max_grad={res_pql.max_grad:.4f}, hessian_ok={res_pql.hessian_ok}",
    )


def _invalid_input_result_or_none(robust: RobustInputs, requested_family: Family):
    if robust.y.size < 3:
        return _failed_solver_result(
            FailedSolverRequest(
                error="fewer than three finite observations after filtering",
                family_fit=requested_family,
                input_diagnostics=robust.input_diag,
            )
        )
    if (
        robust.family_used == "bernoulli"
        and np.unique(robust.y[np.isfinite(robust.y)]).size < 2
    ):
        return _failed_solver_result(
            FailedSolverRequest(
                error="bernoulli response has fewer than two classes after filtering",
                family_fit=robust.family_used,
                input_diagnostics=robust.input_diag,
            )
        )
    return None


def _backend_guard_result_or_none(request: BackendGuardRequest) -> dict | None:
    solver_backend = request.solver_backend
    if solver_backend == "ridge":
        return _ridge_path_result(
            RidgePathRequest(
                robust=request.robust,
                ridge_lambda=request.ridge_lambda,
                n_eff=float("nan"),
                method="fallback_ridge_backend",
                note="solver_backend=ridge; using non-phylogenetic ridge GLM.",
                rho_blend=request.rho_blend,
                solver_method="ridge",
                solver_condition="backend_ridge",
                extra_fields={
                    "pql_dim": request.pql_dim_est,
                    "max_pql_dim": request.max_pql_dim,
                },
            )
        )

    use_pc_guard = (
        solver_backend == "pc_ridge"
        or solver_backend == "auto"
        and request.max_pql_dim > 0
        and request.pql_dim_est > request.max_pql_dim
    )
    if not use_pc_guard:
        return None

    condition = (
        "backend_pc_ridge" if solver_backend == "pc_ridge" else "large_n_pc_ridge"
    )
    return _ridge_path_result(
        RidgePathRequest(
            robust=request.robust,
            ridge_lambda=request.ridge_lambda,
            n_eff=float("nan"),
            method="fallback_pc_ridge_large_n",
            note=(
                f"PQL parameter dimension {request.pql_dim_est} exceeds "
                f"max_pql_dim={request.max_pql_dim}; using calibrated scalable "
                "ridge/PC backend."
            ),
            rho_blend=request.rho_blend,
            solver_method="pc_ridge",
            solver_condition=condition,
            extra_fields={
                "pql_dim": request.pql_dim_est,
                "max_pql_dim": request.max_pql_dim,
            },
        )
    )


def _validate_exact_pql_dimension(
    solver_backend: str, pql_dim_est: int, max_pql_dim: int
) -> None:
    if solver_backend == "exact_pql" and max_pql_dim > 0 and pql_dim_est > max_pql_dim:
        raise ValueError(
            f"solver_backend=exact_pql requires pql_dim={pql_dim_est}, "
            f"which exceeds max_pql_dim={max_pql_dim}; raise max_pql_dim explicitly "
            "or use solver_backend=auto/pc_ridge."
        )


def _early_ridge_result_or_none(request: EarlyRidgeRequest) -> dict | None:
    if request.rho_blend >= 0.85:
        return _ridge_path_result(
            RidgePathRequest(
                robust=request.robust,
                ridge_lambda=request.ridge_lambda,
                n_eff=float(len(request.robust.y)),
                method="fallback_ridge_high_rho",
                note=(
                    f"rho_blend={request.rho_blend:.2f} >= 0.85; "
                    "using ridge GLM (no random effect)."
                ),
                rho_blend=request.rho_blend,
                solver_method="ridge",
                solver_condition="high_rho",
            )
        )

    if np.isfinite(request.n_eff) and request.n_eff < request.neff_threshold:
        return _ridge_path_result(
            RidgePathRequest(
                robust=request.robust,
                ridge_lambda=request.ridge_lambda,
                n_eff=request.n_eff,
                method="fallback_ridge_low_neff",
                note=(
                    f"Low n_eff={request.n_eff:.2f} < {request.neff_threshold}; "
                    f"rho_blend={request.rho_blend}"
                ),
                rho_blend=request.rho_blend,
                solver_method="ridge",
                solver_condition="low_neff",
            )
        )
    return None


def _padded_dimension_guard_result_or_none(
    request: PaddedDimensionGuardRequest,
) -> dict | None:
    if request.max_pql_dim <= 0 or request.pql_dim <= request.max_pql_dim:
        return None
    return _ridge_path_result(
        RidgePathRequest(
            robust=request.robust,
            ridge_lambda=request.ridge_lambda,
            n_eff=request.n_eff,
            method="fallback_ridge_pql_dim_guard",
            note=(
                f"PQL parameter dimension {request.pql_dim} exceeds "
                f"max_pql_dim={request.max_pql_dim}; using ridge GLM."
            ),
            rho_blend=request.rho_blend,
            solver_method="ridge",
            solver_condition="pql_dim_guard",
            extra_fields={
                "pql_dim": request.pql_dim,
                "max_pql_dim": int(request.max_pql_dim),
            },
        )
    )


def _build_solve_context(call: RobustSolveCall) -> RobustSolveContext:
    opts, backend, ridge_lambda = _configure_solver_options(
        SolverOptionsRequest(
            options=call.options,
            ridge_lambda=call.ridge_lambda,
            max_iter=call.max_iter,
            solver_backend=call.solver_backend,
        )
    )
    robust = _prepare_robust_inputs(
        RobustPrepareInput(
            x_pheno=call.x_pheno,
            y=call.y,
            P_cov=call.P_cov,
            offset=call.offset,
            covariates=call.covariates,
            weights=call.weights,
            family=call.family,
            options=opts,
        )
    )
    return RobustSolveContext(
        robust=robust,
        options=opts,
        solver_backend=backend,
        ridge_lambda=ridge_lambda,
        neff_threshold=call.neff_threshold,
        rho_blend=float(max(0.0, min(1.0, call.rho_blend))),
        pad_to_n=call.pad_to_n,
    )


def _pql_or_ridge_result(request: PqlOrRidgeRequest) -> dict:
    context = request.context
    early_ridge = _early_ridge_result_or_none(
        EarlyRidgeRequest(
            robust=context.robust,
            ridge_lambda=context.ridge_lambda,
            n_eff=request.n_eff,
            neff_threshold=context.neff_threshold,
            rho_blend=context.rho_blend,
        )
    )
    if early_ridge is not None:
        return early_ridge

    padded = _prepare_padded_pql_inputs(
        context.robust, request.P_blend, context.pad_to_n
    )
    padded_guard = _padded_dimension_guard_result_or_none(
        PaddedDimensionGuardRequest(
            robust=context.robust,
            ridge_lambda=context.ridge_lambda,
            n_eff=request.n_eff,
            rho_blend=context.rho_blend,
            pql_dim=padded.pql_dim,
            max_pql_dim=int(getattr(context.options, "max_pql_dim", 0) or 0),
        )
    )
    if padded_guard is not None:
        return padded_guard

    pql_result, failure_reason = _fit_pql_path(
        PqlFitRequest(
            robust=context.robust,
            padded=padded,
            blend_cache_key=request.blend_cache_key,
            options=context.options,
            n_eff=request.n_eff,
            rho_blend=context.rho_blend,
        )
    )
    if pql_result is not None:
        return pql_result

    return _ridge_path_result(
        RidgePathRequest(
            robust=context.robust,
            ridge_lambda=context.ridge_lambda,
            n_eff=request.n_eff,
            method="fallback_ridge",
            note=f"PQL failed or did not converge; {failure_reason}",
            rho_blend=context.rho_blend,
            solver_method="ridge",
            solver_condition="pql_failure",
        )
    )


def _solve_valid_robust_context(context: RobustSolveContext) -> dict:
    pql_dim_est = _pql_dimension(
        context.robust.y.shape[0], context.robust.covariates, context.pad_to_n
    )
    max_pql_dim = int(getattr(context.options, "max_pql_dim", 0) or 0)

    backend_guard = _backend_guard_result_or_none(
        BackendGuardRequest(
            robust=context.robust,
            solver_backend=context.solver_backend,
            ridge_lambda=context.ridge_lambda,
            rho_blend=context.rho_blend,
            pql_dim_est=pql_dim_est,
            max_pql_dim=max_pql_dim,
        )
    )
    if backend_guard is not None:
        return backend_guard
    _validate_exact_pql_dimension(context.solver_backend, pql_dim_est, max_pql_dim)

    P_blend, n_eff, blend_cache_key = _cached_blended_covariance(
        context.robust.P_cov, context.rho_blend, context.robust.family_used
    )
    return _pql_or_ridge_result(
        PqlOrRidgeRequest(
            context=context,
            P_blend=P_blend,
            n_eff=n_eff,
            blend_cache_key=blend_cache_key,
        )
    )


def _require_array_arg(name: str, value):
    if value is None:
        raise TypeError(f"missing required argument: {name}")
    return value


def _reject_unknown_options(options: dict) -> None:
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"unexpected keyword argument(s): {names}")


def _required_solver_arrays(
    x_pheno: np.ndarray,
    y: np.ndarray | None,
    P_cov: np.ndarray | None,
) -> RequiredSolverArrays:
    return RequiredSolverArrays(
        x_pheno=x_pheno,
        y=_require_array_arg("y", y),
        P_cov=_require_array_arg("P_cov", P_cov),
    )


def _pop_common_solver_options(
    options: dict,
    *,
    ridge_lambda_default: float,
) -> dict:
    return {
        "family": options.pop("family", "bernoulli"),
        "ridge_lambda": options.pop("ridge_lambda", ridge_lambda_default),
        "rho_blend": options.pop("rho_blend", 0.0),
        "neff_threshold": options.pop("neff_threshold", 15.0),
        "max_iter": options.pop("max_iter", None),
    }


def _solve_call_from_options(
    x_pheno: np.ndarray,
    y: np.ndarray | None,
    P_cov: np.ndarray | None,
    options: dict,
) -> RobustSolveCall:
    opts = dict(options)
    arrays = _required_solver_arrays(x_pheno, y, P_cov)
    common_options = _pop_common_solver_options(opts, ridge_lambda_default=0.25)
    call = RobustSolveCall(
        x_pheno=arrays.x_pheno,
        y=arrays.y,
        P_cov=arrays.P_cov,
        offset=opts.pop("offset", None),
        covariates=opts.pop("covariates", None),
        weights=opts.pop("weights", None),
        **common_options,
        options=opts.pop("options", None),
        pad_to_n=opts.pop("pad_to_n", None),
        solver_backend=opts.pop("solver_backend", "auto"),
    )
    _reject_unknown_options(opts)
    return call


def _solve_glmm_robust_call(call: RobustSolveCall) -> dict:
    context = _build_solve_context(call)
    invalid_result = _invalid_input_result_or_none(context.robust, call.family)
    if invalid_result is not None:
        return invalid_result
    return _solve_valid_robust_context(context)


def solve_glmm_robust(
    x_pheno: np.ndarray | RobustSolveCall,
    y: np.ndarray | None = None,
    P_cov: np.ndarray | None = None,
    **options,
) -> dict:
    """Tiered solver: try full phylogenetic PQL, fall back to ridge GLM."""

    if isinstance(x_pheno, RobustSolveCall):
        if y is not None or P_cov is not None or options:
            raise TypeError("RobustSolveCall cannot be combined with other arguments")
        return _solve_glmm_robust_call(x_pheno)
    return _solve_glmm_robust_call(_solve_call_from_options(x_pheno, y, P_cov, options))


def _null_permutation_call_from_options(
    x_pheno: np.ndarray,
    y: np.ndarray | None,
    P_cov: np.ndarray | None,
    options: dict,
) -> NullPermutationCall:
    opts = dict(options)
    arrays = _required_solver_arrays(x_pheno, y, P_cov)
    common_options = _pop_common_solver_options(opts, ridge_lambda_default=0.10)
    call = NullPermutationCall(
        x_pheno=arrays.x_pheno,
        y=arrays.y,
        P_cov=arrays.P_cov,
        **common_options,
        n_perms=opts.pop("n_perms", 1000),
        chunk=opts.pop("chunk", 128),
        seed=opts.pop("seed", 0),
    )
    _reject_unknown_options(opts)
    return call


def _run_null_permutation_call(call: NullPermutationCall) -> np.ndarray:
    x = jnp.asarray(call.x_pheno, dtype=jnp.float64)
    y_arr = jnp.asarray(call.y, dtype=jnp.float64)

    rho = float(max(0.0, min(1.0, call.rho_blend)))
    P_blend = (1.0 - rho) * np.asarray(call.P_cov, float) + rho * np.eye(
        call.P_cov.shape[0]
    )
    n_eff = calculate_neff_from_cov(P_blend)
    force_ridge = (rho >= 0.85) or (np.isfinite(n_eff) and n_eff < call.neff_threshold)

    rng = jr.PRNGKey(call.seed)
    z_all: list[np.ndarray] = []

    if force_ridge:
        remaining = call.n_perms
        while remaining > 0:
            batch = min(call.chunk, remaining)
            rng, sub = jr.split(rng)
            keys = jr.split(sub, batch)
            y_batch = jax.vmap(lambda k: jr.permutation(k, y_arr))(keys)
            beta_b, se_b = jax.vmap(
                lambda yy: _ridge_logistic_beta_se(x, yy, call.ridge_lambda)
            )(y_batch)
            z_batch = (beta_b / jnp.sqrt(se_b * se_b)).astype(np.float64)
            z_all.append(np.asarray(z_batch))
            remaining -= batch
        return np.concatenate(z_all, axis=0)[: call.n_perms]

    z_scores = []
    for _ in range(call.n_perms):
        rng, sub = jr.split(rng)
        y_perm = np.asarray(jr.permutation(sub, y_arr))
        res = solve_glmm_robust(
            np.asarray(x),
            np.asarray(y_perm),
            call.P_cov,
            family=call.family,
            ridge_lambda=call.ridge_lambda,
            neff_threshold=call.neff_threshold,
            max_iter=call.max_iter,
            rho_blend=call.rho_blend,
        )
        z_scores.append(float(res.get("z_beta", float("nan"))))
    return np.asarray(z_scores, dtype=float)


def run_null_permutations(
    x_pheno: np.ndarray | NullPermutationCall,
    y: np.ndarray | None = None,
    P_cov: np.ndarray | None = None,
    **options,
) -> np.ndarray:
    """Compute null permutation z-scores quickly."""

    if isinstance(x_pheno, NullPermutationCall):
        if y is not None or P_cov is not None or options:
            raise TypeError(
                "NullPermutationCall cannot be combined with other arguments"
            )
        return _run_null_permutation_call(x_pheno)
    call = _null_permutation_call_from_options(x_pheno, y, P_cov, options)
    return _run_null_permutation_call(call)
