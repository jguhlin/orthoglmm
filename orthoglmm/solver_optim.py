"""Optimizer loop helpers for fixed-covariance PQL/Laplace fits."""

from __future__ import annotations

import types

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import jit
from jax.scipy import optimize

from orthoglmm.solver_pql import (
    _pql_grad_hess_loss_dynamic,
    _pql_loss_dynamic,
    _pql_newton_step_dynamic,
    _pql_newton_step_from_hess_dynamic,
)


def run_pql_optimizer(opts, init_params, loss_fn, dynamic_args):
    """Run either damped Newton or BFGS for one PQL target."""

    if not bool(opts.use_newton):
        loss_fn_jit = jit(loss_fn)
        res = optimize.minimize(
            loss_fn_jit,
            init_params,
            method="BFGS",
            tol=opts.tol,
            options={"maxiter": opts.maxiter},
        )
        return res.x, res, loss_fn

    params = init_params
    damping = 1.0
    nit = 0
    success = False
    for i in range(max(1, opts.maxiter)):
        nit = i + 1
        try:
            if bool(getattr(opts, "pql_reuse_newton_hessian", True)):
                loss_prev, grad_val, hess_val, max_g = _pql_grad_hess_loss_dynamic(
                    params, *dynamic_args
                )
                accepted = False
                for _damp_try in range(8):
                    new_params, loss_new = _pql_newton_step_from_hess_dynamic(
                        params,
                        grad_val,
                        hess_val,
                        damping,
                        *dynamic_args,
                    )
                    if loss_new < loss_prev:
                        params = new_params
                        damping = jnp.maximum(1e-4, damping * 0.5)
                        accepted = True
                        break
                    damping = damping * 5.0
                if not accepted:
                    damping = damping * 10.0
                elif float(max_g) < opts.grad_tol:
                    success = True
                    break
            else:
                new_params, max_g, loss_prev, loss_new = _pql_newton_step_dynamic(
                    params,
                    damping,
                    *dynamic_args,
                )
                if loss_new < loss_prev:
                    params = new_params
                    damping = jnp.maximum(1e-4, damping * 0.5)
                    if float(max_g) < opts.grad_tol:
                        success = True
                        break
                else:
                    damping = damping * 5.0
        except Exception:
            damping = damping * 10.0
            continue

    res = types.SimpleNamespace(
        success=success,
        nit=nit,
        fun=float(_pql_loss_dynamic(params, *dynamic_args)),
        message="newton",
    )
    return params, res, loss_fn
