"""PQL likelihood and Newton kernels for the deterministic solver."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

import jax

# Float64 is required for ill-conditioned phylogenetic covariance operations.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import jax.scipy as jsp  # noqa: E402
from jax import jit  # noqa: E402

Array = jax.Array
Family = Literal["bernoulli", "poisson", "gaussian"]
_NUMERICAL_LINEAR_ALGEBRA_ERRORS = (
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
    ValueError,
)


@dataclass(frozen=True)
class LinearPredictorInput:
    x_pheno: Array
    offset: Array
    covariates: Optional[Array]
    L_phylo: Array
    mask: Array


def _log_likelihood(
    y: Array, eta: Array, family: Family, mask: Array, weights: Array
) -> Array:
    if family == "bernoulli":
        ll_point = y * -jax.nn.softplus(-eta) + (1.0 - y) * -jax.nn.softplus(eta)
    elif family == "poisson":
        rate = jnp.exp(jnp.clip(eta, -30.0, 30.0))
        ll_point = y * jnp.log(rate + 1e-12) - rate - jax.lax.lgamma(y + 1.0)
    elif family == "gaussian":
        ll_point = -0.5 * (y - eta) ** 2
    else:
        raise ValueError(f"Unsupported family: {family}")

    return jnp.sum(ll_point * weights * mask)


def _pql_loss(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Optional[Array],
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> Array:
    alpha = params[0]
    beta = params[1]

    idx = 2
    cov_term = 0.0
    if covariates is not None:
        n_cov = covariates.shape[1]
        gamma = params[idx : idx + n_cov]
        cov_term = jnp.dot(covariates, gamma)
        idx += n_cov
    log_sigma = params[idx]
    u_raw = params[idx + 1 :]

    sigma_phylo = jnp.exp(log_sigma)
    n = x_pheno.shape[0]
    if clamp_small_sigma and n <= 15:
        sigma_phylo = jnp.minimum(sigma_phylo, 0.5)
    u = sigma_phylo * (L_phylo @ (u_raw * mask))
    eta = alpha + beta * x_pheno + offset + u + cov_term

    log_lik = _log_likelihood(y, eta, family, mask, weights)
    log_prior_u = -0.5 * jnp.sum((u_raw * mask) ** 2)
    log_prior_beta = -0.5 * focal_ridge_lambda * (beta**2)
    log_prior_gamma = 0.0
    if covariates is not None:
        log_prior_gamma = -0.5 * ridge_lambda_cov * jnp.sum(gamma**2)
    log_prior_sigma = -0.5 * (log_sigma**2)

    penalty = 0.0
    if family == "gaussian":
        total_var = 1.0 + sigma_phylo**2
        penalty = 50.0 * (total_var - 1.0) ** 2

    return (
        -(log_lik + log_prior_u + log_prior_beta + log_prior_gamma + log_prior_sigma)
        + penalty
    )


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_loss_dynamic(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> Array:
    """PQL loss with all data as dynamic JAX args.

    Keeping this function object stable lets XLA reuse compiled executables
    across null solves with the same padded shapes. The closure-based fallback
    below is retained for scipy/BFGS, but the production Newton path should use
    this dynamic form to avoid one compilation per null task.
    """

    return _pql_loss(
        params,
        x_pheno=x_pheno,
        y=y,
        L_phylo=L_phylo,
        offset=offset,
        mask=mask,
        covariates=covariates,
        weights=weights,
        ridge_lambda=ridge_lambda,
        ridge_lambda_cov=ridge_lambda_cov,
        focal_ridge_lambda=focal_ridge_lambda,
        family=family,
        clamp_small_sigma=clamp_small_sigma,
    )


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_newton_step_dynamic(
    params: Array,
    damping: float,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array, Array, Array]:
    loss_args = (
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    g = jax.grad(_pql_loss_dynamic)(params, *loss_args)
    H = jax.hessian(_pql_loss_dynamic)(params, *loss_args)
    H_damp = H + damping * jnp.eye(H.shape[0])
    L_H = jnp.linalg.cholesky(H_damp)
    step = jsp.linalg.cho_solve((L_H, True), -g)
    new_params = params + step
    loss_prev = _pql_loss_dynamic(params, *loss_args)
    loss_new = _pql_loss_dynamic(new_params, *loss_args)
    return new_params, jnp.max(jnp.abs(g)), loss_prev, loss_new


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_grad_hess_loss_dynamic(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array, Array, Array]:
    loss_args = (
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    loss_val = _pql_loss_dynamic(params, *loss_args)
    grad_val = jax.grad(_pql_loss_dynamic)(params, *loss_args)
    hess_val = jax.hessian(_pql_loss_dynamic)(params, *loss_args)
    return loss_val, grad_val, hess_val, jnp.max(jnp.abs(grad_val))


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_newton_step_from_hess_dynamic(
    params: Array,
    grad_val: Array,
    hess_val: Array,
    damping: float,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array]:
    H_damp = hess_val + damping * jnp.eye(hess_val.shape[0])
    L_H = jnp.linalg.cholesky(H_damp)
    step = jsp.linalg.cho_solve((L_H, True), -grad_val)
    new_params = params + step
    loss_new = _pql_loss_dynamic(
        new_params,
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    return new_params, loss_new


@functools.partial(jit, static_argnames=("family", "clamp_small_sigma"))
def _pql_grad_hess_dynamic(
    params: Array,
    x_pheno: Array,
    y: Array,
    L_phylo: Array,
    offset: Array,
    mask: Array,
    covariates: Array,
    weights: Array,
    ridge_lambda: float,
    ridge_lambda_cov: float,
    focal_ridge_lambda: float,
    family: Family,
    clamp_small_sigma: bool,
) -> tuple[Array, Array, Array]:
    loss_args = (
        x_pheno,
        y,
        L_phylo,
        offset,
        mask,
        covariates,
        weights,
        ridge_lambda,
        ridge_lambda_cov,
        focal_ridge_lambda,
        family,
        clamp_small_sigma,
    )
    loss_val = _pql_loss_dynamic(params, *loss_args)
    grad_val = jax.grad(_pql_loss_dynamic)(params, *loss_args)
    hess_val = jax.hessian(_pql_loss_dynamic)(params, *loss_args)
    return loss_val, grad_val, hess_val


def _linear_predictor(params: Array, inputs: LinearPredictorInput) -> Array:
    alpha = params[0]
    beta = params[1]
    idx = 2
    cov_term = 0.0
    if inputs.covariates is not None:
        n_cov = inputs.covariates.shape[1]
        gamma = params[idx : idx + n_cov]
        cov_term = jnp.dot(inputs.covariates, gamma)
        idx += n_cov
    log_sigma = params[idx]
    u_raw = params[idx + 1 :]
    sigma_phylo = jnp.exp(log_sigma)
    u = sigma_phylo * (inputs.L_phylo @ (u_raw * inputs.mask))
    return alpha + beta * inputs.x_pheno + inputs.offset + cov_term + u


def _grad_hess_metrics(
    loss_fn, params, jitter: float, n_fixed: int = 2
) -> tuple[float, float, float, bool]:
    """Return (var_beta, grad_fixed_max, grad_random_max, hess_ok).

    Uses full Hessian when stable; otherwise falls back to Schur complement
    profile variance (marginalizing over random effects).

    ``n_fixed`` is the number of fixed-effect parameters at the start of
    ``params`` (alpha, beta, and any covariates).  The remaining entries
    are treated as random-effect / variance parameters for the Schur
    complement.
    """

    grads = jax.grad(loss_fn)(params)
    grad_fixed_max = float(
        jnp.max(jnp.abs(grads[: n_fixed + 1]))
    )  # fixed effects + log_sigma
    grad_random_max = (
        float(jnp.max(jnp.abs(grads[n_fixed + 1 :])))
        if grads.shape[0] > n_fixed + 1
        else 0.0
    )

    H = jax.hessian(loss_fn)(params)
    H_reg = H + jitter * jnp.eye(H.shape[0])
    var_beta_full = float("nan")
    hess_ok = True
    try:
        L_H = jnp.linalg.cholesky(H_reg)
        e_beta = jnp.zeros((H.shape[0],), dtype=H.dtype).at[1].set(1.0)
        beta_col = jsp.linalg.cho_solve((L_H, True), e_beta)
        var_beta_full = float(beta_col[1])
    except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        hess_ok = False

    # Profile fallback via Schur complement if full inversion is bad.
    # S = H_ff - H_fr @ inv(H_rr) @ H_rf gives the marginal variance of
    # fixed effects after integrating out random effects.
    var_beta_profile = float("nan")
    try:
        H_ff = H_reg[:n_fixed, :n_fixed]
        H_fr = H_reg[:n_fixed, n_fixed:]
        H_rr = H_reg[n_fixed:, n_fixed:]
        S = H_ff - H_fr @ jnp.linalg.solve(H_rr, H_fr.T)
        S_reg = S + jitter * jnp.eye(S.shape[0])
        var_beta_profile = float(jnp.linalg.inv(S_reg)[1, 1])
    except _NUMERICAL_LINEAR_ALGEBRA_ERRORS:
        hess_ok = False

    # Choose variance: prefer full if finite and not absurdly large.
    if not np.isfinite(var_beta_full) or var_beta_full > 50.0:
        var_beta = var_beta_profile
    else:
        var_beta = var_beta_full
    hess_ok = hess_ok and np.isfinite(var_beta) and (var_beta > 0)
    return var_beta, grad_fixed_max, grad_random_max, hess_ok
