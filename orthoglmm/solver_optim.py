"""Optimizer loop helpers for fixed-covariance PQL/Laplace fits."""

from __future__ import annotations

import types

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax import jit  # noqa: E402
from jax.scipy import optimize  # noqa: E402

from orthoglmm.solver_pql import (  # noqa: E402
    _pql_grad_hess_loss_dynamic,
    _pql_loss_dynamic,
    _pql_newton_step_dynamic,
    _pql_newton_step_from_hess_dynamic,
)


def run_pql_optimizer(opts, init_params, loss_fn, dynamic_args):
    """Run either damped Newton or BFGS for one PQL target."""

    if not bool(opts.use_newton):
        return _run_bfgs_optimizer(opts, init_params, loss_fn)
    return _run_newton_optimizer(opts, init_params, loss_fn, dynamic_args)


def _run_bfgs_optimizer(opts, init_params, loss_fn):
    loss_fn_jit = jit(loss_fn)
    res = optimize.minimize(
        loss_fn_jit,
        init_params,
        method="BFGS",
        tol=opts.tol,
        options={"maxiter": opts.maxiter},
    )
    return res.x, res, loss_fn


def _run_newton_optimizer(opts, init_params, loss_fn, dynamic_args):
    params = init_params
    damping = 1.0
    nit = 0
    success = False
    for i in range(max(1, opts.maxiter)):
        nit = i + 1
        try:
            params, damping, converged = _newton_iteration(
                opts, params, damping, dynamic_args
            )
            if converged:
                success = True
                break
        except (ArithmeticError, FloatingPointError, ValueError):
            damping = damping * 10.0

    res = types.SimpleNamespace(
        success=success,
        nit=nit,
        fun=float(_pql_loss_dynamic(params, *dynamic_args)),
        message="newton",
    )
    return params, res, loss_fn


def _newton_iteration(opts, params, damping, dynamic_args):
    if bool(getattr(opts, "pql_reuse_newton_hessian", True)):
        return _reuse_hessian_newton_iteration(opts, params, damping, dynamic_args)
    return _fresh_hessian_newton_iteration(opts, params, damping, dynamic_args)


def _reuse_hessian_newton_iteration(opts, params, damping, dynamic_args):
    loss_prev, grad_val, hess_val, max_g = _pql_grad_hess_loss_dynamic(
        params, *dynamic_args
    )
    step = _accepted_reuse_hessian_step(
        params, grad_val, hess_val, damping, loss_prev, dynamic_args
    )
    if step is None:
        return params, damping * 10.0, False
    new_params, new_damping = step
    return new_params, new_damping, float(max_g) < opts.grad_tol


def _accepted_reuse_hessian_step(
    params, grad_val, hess_val, damping, loss_prev, dynamic_args
):
    for _damp_try in range(8):
        new_params, loss_new = _pql_newton_step_from_hess_dynamic(
            params,
            grad_val,
            hess_val,
            damping,
            *dynamic_args,
        )
        if loss_new < loss_prev:
            return new_params, jnp.maximum(1e-4, damping * 0.5)
        damping = damping * 5.0
    return None


def _fresh_hessian_newton_iteration(opts, params, damping, dynamic_args):
    new_params, max_g, loss_prev, loss_new = _pql_newton_step_dynamic(
        params,
        damping,
        *dynamic_args,
    )
    if loss_new < loss_prev:
        new_damping = jnp.maximum(1e-4, damping * 0.5)
        return new_params, new_damping, float(max_g) < opts.grad_tol
    return params, damping * 5.0, False
