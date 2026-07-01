"""Inference and bias-correction helpers for deterministic GLMM fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402

from orthoglmm.solver_firth import _run_firth_refit  # noqa: E402
from orthoglmm.solver_pql import _pql_loss_dynamic  # noqa: E402
from orthoglmm.solver_utils import NUMERICAL_LINEAR_ALGEBRA_ERRORS  # noqa: E402
from orthoglmm.statistics import two_sided_p_from_z  # noqa: E402

_FIRTH_REFIT_ERRORS = (
    ArithmeticError,
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    TypeError,
    ValueError,
)


@dataclass
class FirthCorrection:
    alpha: float
    beta: float
    se: float
    z: float
    wald_p: float
    max_grad: float
    status: str | None


@dataclass
class FirthRefitRequest:
    family: str
    opts: object
    alpha_hat: float
    beta_hat: float
    se_beta: float
    z_beta: float
    wald_p: float
    hessian_ok: bool
    max_grad: float
    x: object
    y: object
    mask: object
    warm: object
    best_np: np.ndarray
    n_cov: int
    covariates: object
    offset: object
    weights: object


def _binary_like(values: np.ndarray) -> bool:
    vals = np.unique(np.asarray(values, dtype=float)[np.isfinite(values)])
    return bool(vals.size <= 2 and np.all(np.isin(vals, [0.0, 1.0])))


def needs_firth_refit(
    *,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    beta_hat: float,
    se_beta: float,
    z_beta: float,
    hessian_ok: bool,
    max_grad: float,
    grad_tol: float,
) -> bool:
    mask_bool = np.asarray(mask) > 0
    y_valid = np.asarray(y, dtype=float)[mask_bool]
    x_valid = np.asarray(x, dtype=float)[mask_bool]
    finite = np.isfinite(y_valid) & np.isfinite(x_valid)
    y_valid = y_valid[finite]
    x_valid = x_valid[finite]
    if y_valid.size < 3:
        return False
    class_counts = [int(np.sum(y_valid == cls)) for cls in (0.0, 1.0)]
    if min(class_counts) <= 2:
        return True
    if not (np.isfinite(beta_hat) and np.isfinite(se_beta) and np.isfinite(z_beta)):
        return True
    if not hessian_ok or se_beta <= 0 or abs(beta_hat) >= 5.0:
        return True
    if np.isfinite(max_grad) and max_grad > 10.0 * float(grad_tol):
        return True
    if _binary_like(x_valid):
        xv = (x_valid > 0.5).astype(int)
        yv = (y_valid > 0.5).astype(int)
        cells = np.array(
            [
                np.sum((xv == 0) & (yv == 0)),
                np.sum((xv == 0) & (yv == 1)),
                np.sum((xv == 1) & (yv == 0)),
                np.sum((xv == 1) & (yv == 1)),
            ],
            dtype=int,
        )
        if np.any(cells == 0):
            return True
    return False


def beta_variance_from_hessian(
    *,
    best,
    hessian,
    opts,
    n_fixed: int,
    dynamic_args,
) -> tuple[float, bool]:
    """Estimate focal-beta variance from Hessian with Schur/finite-diff fallback."""

    hessian_ok = True
    try:
        h_reg = hessian + opts.hessian_jitter * jnp.eye(hessian.shape[0])
        chol = jnp.linalg.cholesky(h_reg)
        e_beta = jnp.zeros((hessian.shape[0],), dtype=hessian.dtype).at[1].set(1.0)
        beta_col = jsp.linalg.cho_solve((chol, True), e_beta)
        var_beta = float(beta_col[1])
    except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        hessian_ok = False
        h_reg = hessian + opts.hessian_jitter * jnp.eye(hessian.shape[0])
        var_beta = float("nan")

    if (not np.isfinite(var_beta)) or var_beta <= 0:
        try:
            h_ff = h_reg[:n_fixed, :n_fixed]
            h_fr = h_reg[:n_fixed, n_fixed:]
            h_rr = h_reg[n_fixed:, n_fixed:]
            schur = h_ff - h_fr @ jnp.linalg.solve(h_rr, h_fr.T)
            schur_reg = schur + opts.hessian_jitter * jnp.eye(schur.shape[0])
            var_beta = float(jnp.linalg.inv(schur_reg)[1, 1])
        except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
            hessian_ok = False

    if (not np.isfinite(var_beta)) or var_beta <= 0:
        try:
            eps = 1e-4
            b0 = float(best[1])
            f_plus = _pql_loss_dynamic(best.at[1].set(b0 + eps), *dynamic_args)
            f_minus = _pql_loss_dynamic(best.at[1].set(b0 - eps), *dynamic_args)
            f0 = _pql_loss_dynamic(best.at[1].set(b0), *dynamic_args)
            second = (f_plus - 2 * f0 + f_minus) / (eps**2)
            if np.isfinite(second) and second > 0:
                var_beta = float(1.0 / (second + 1e-8))
        except NUMERICAL_LINEAR_ALGEBRA_ERRORS:
            hessian_ok = False
    return var_beta, hessian_ok


def wald_stats(beta_hat: float, se_beta: float) -> tuple[float, float]:
    z_beta = (
        float(beta_hat / se_beta)
        if np.isfinite(se_beta) and se_beta > 0
        else float("nan")
    )
    p_val = float(two_sided_p_from_z([z_beta])[0])
    return z_beta, p_val


def fixed_effect_stats(
    best: np.ndarray,
    var_beta: float,
) -> tuple[float, float, float, float, float]:
    alpha_hat = float(best[0])
    beta_hat = float(best[1])
    se_beta = (
        float(np.sqrt(var_beta))
        if np.isfinite(var_beta) and var_beta > 0
        else float("nan")
    )
    z_beta, wald_p = wald_stats(beta_hat, se_beta)
    return alpha_hat, beta_hat, se_beta, z_beta, wald_p


def apply_firth_refit(request: FirthRefitRequest) -> FirthCorrection:
    should_firth, status = _firth_decision(request)
    if not should_firth:
        return _firth_correction_from_request(request, status)
    try:
        firth_res = _run_firth_initializations(
            _firth_beta_seeds(request),
            x=request.x,
            y=request.y,
            covariates=request.covariates,
            offset=np.asarray(request.offset, dtype=np.float64),
            weights=request.weights,
            mask=request.mask,
            opts=request.opts,
        )
        return _firth_correction_from_result(request, firth_res, status)
    except _FIRTH_REFIT_ERRORS:
        return _firth_correction_from_request(request, "firth_error")


def _firth_decision(request: FirthRefitRequest) -> tuple[bool, str | None]:
    policy = _firth_policy(request.family, request.opts)
    if request.family != "bernoulli" or policy == "never":
        return False, None
    if policy == "always":
        return True, None

    should_firth = needs_firth_refit(
        x=np.asarray(request.x, dtype=float),
        y=np.asarray(request.y, dtype=float),
        mask=np.asarray(request.mask, dtype=float),
        beta_hat=request.beta_hat,
        se_beta=request.se_beta,
        z_beta=request.z_beta,
        hessian_ok=request.hessian_ok,
        max_grad=request.max_grad,
        grad_tol=float(request.opts.grad_tol),
    )
    return should_firth, None if should_firth else "firth_skipped_auto"


def _firth_policy(family: str, opts) -> str:
    policy = str(getattr(opts, "firth_policy", "always") or "always").lower()
    if not bool(getattr(opts, "use_firth", True)):
        policy = "never"
    if family == "bernoulli" and policy not in {"always", "auto", "never"}:
        raise ValueError(f"Unsupported firth_policy: {policy}")
    return policy


def _firth_beta_seeds(request: FirthRefitRequest) -> list[np.ndarray]:
    cov_zero = np.zeros(request.n_cov, dtype=np.float64)
    warm_seed = np.concatenate(
        [np.asarray(request.warm[0:2], dtype=np.float64), cov_zero]
    )
    best_seed = np.asarray(request.best_np[: 2 + request.n_cov], dtype=np.float64)
    best_seed = np.clip(np.nan_to_num(best_seed, nan=0.0), -10.0, 10.0)
    return [best_seed, warm_seed, np.zeros_like(best_seed)]


def _firth_correction_from_request(
    request: FirthRefitRequest, status: str | None
) -> FirthCorrection:
    return FirthCorrection(
        request.alpha_hat,
        request.beta_hat,
        request.se_beta,
        request.z_beta,
        request.wald_p,
        request.max_grad,
        status,
    )


def _firth_correction_from_result(
    request: FirthRefitRequest,
    firth_res,
    status: str | None,
) -> FirthCorrection:
    if not (firth_res and firth_res.get("success") and firth_res.get("cov") is not None):
        if firth_res is not None:
            status = "firth_failed"
        return _firth_correction_from_request(request, status)

    alpha_hat, beta_hat, se_beta, z_beta, wald_p, status = _accept_firth_result(
        firth_res,
        alpha_hat=request.alpha_hat,
        beta_hat=request.beta_hat,
        se_beta=request.se_beta,
        z_beta=request.z_beta,
        wald_p=request.wald_p,
    )
    max_grad = max(request.max_grad, float(firth_res.get("grad_norm", 0.0)))
    return FirthCorrection(
        alpha_hat, beta_hat, se_beta, z_beta, wald_p, max_grad, status
    )


def _run_firth_initializations(beta_seeds: list[np.ndarray], **kwargs):
    firth_res = None
    for beta_seed in beta_seeds:
        firth_try = _run_firth_refit(
            kwargs["x"],
            kwargs["y"],
            kwargs["covariates"],
            kwargs["offset"],
            kwargs["weights"],
            kwargs["mask"],
            beta_seed,
            kwargs["opts"],
        )
        firth_res = firth_try
        if firth_try and firth_try.get("success") and firth_try.get("cov") is not None:
            break
    return firth_res


def _accept_firth_result(
    firth_res,
    *,
    alpha_hat: float,
    beta_hat: float,
    se_beta: float,
    z_beta: float,
    wald_p: float,
) -> tuple[float, float, float, float, float, str]:
    firth_beta = firth_res["beta"]
    firth_cov = firth_res["cov"]
    firth_beta_abs = (
        abs(float(firth_beta[1])) if firth_beta.shape[0] > 1 else float("inf")
    )
    if not (np.isfinite(firth_beta_abs) and firth_beta_abs <= abs(beta_hat) + 1e-9):
        return alpha_hat, beta_hat, se_beta, z_beta, wald_p, "firth_refit_guarded"

    alpha_hat = float(firth_beta[0])
    beta_hat = float(firth_beta[1])
    cov_beta = float(firth_cov[1, 1]) if firth_cov.shape[0] > 1 else float("nan")
    if np.isfinite(cov_beta) and cov_beta > 0:
        se_beta = float(np.sqrt(cov_beta))
    z_beta, wald_p = wald_stats(beta_hat, se_beta)
    return alpha_hat, beta_hat, se_beta, z_beta, wald_p, "firth_refit"
