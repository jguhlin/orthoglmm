from __future__ import annotations

import types

import jax.numpy as jnp
import pytest

from orthoglmm import solver_optim as optim


def _opts(**overrides):
    values = {
        "use_newton": True,
        "tol": 1e-6,
        "maxiter": 3,
        "grad_tol": 1e-4,
        "pql_reuse_newton_hessian": True,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def test_run_pql_optimizer_dispatches_bfgs(monkeypatch):
    expected_params = jnp.array([1.0])
    expected_result = types.SimpleNamespace(success=True)

    def fake_bfgs(opts, init_params, loss_fn):
        assert not opts.use_newton
        assert init_params.shape == (1,)
        return expected_params, expected_result, loss_fn

    monkeypatch.setattr(optim, "_run_bfgs_optimizer", fake_bfgs)

    params, result, returned_loss = optim.run_pql_optimizer(
        _opts(use_newton=False), jnp.array([0.0]), lambda x: x[0] ** 2, ()
    )

    assert params is expected_params
    assert result is expected_result
    assert callable(returned_loss)


def test_reuse_hessian_newton_converges_when_step_improves(monkeypatch):
    init_params = jnp.array([0.0])

    monkeypatch.setattr(
        optim,
        "_pql_grad_hess_loss_dynamic",
        lambda params, *args: (10.0, jnp.array([1.0]), jnp.eye(1), 1e-5),
    )
    monkeypatch.setattr(
        optim,
        "_pql_newton_step_from_hess_dynamic",
        lambda params, grad, hess, damping, *args: (params + 1.0, 9.0),
    )
    monkeypatch.setattr(optim, "_pql_loss_dynamic", lambda params, *args: params[0])

    params, result, _ = optim.run_pql_optimizer(
        _opts(grad_tol=1e-4), init_params, lambda x: x[0], ()
    )

    assert float(params[0]) == pytest.approx(1.0)
    assert result.success is True
    assert result.nit == 1


def test_fresh_hessian_newton_rejects_non_improving_step(monkeypatch):
    init_params = jnp.array([0.0])

    monkeypatch.setattr(
        optim,
        "_pql_newton_step_dynamic",
        lambda params, damping, *args: (params + 1.0, 1.0, 5.0, 6.0),
    )

    params, damping, converged = optim._fresh_hessian_newton_iteration(
        _opts(pql_reuse_newton_hessian=False), init_params, 2.0, ()
    )

    assert float(params[0]) == pytest.approx(0.0)
    assert damping == pytest.approx(10.0)
    assert converged is False


def test_newton_loop_retries_value_errors_but_not_keyboard_interrupt(monkeypatch):
    calls = {"count": 0}

    def flaky_iteration(opts, params, damping, dynamic_args):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("singular Hessian")
        return params + 2.0, damping, True

    monkeypatch.setattr(optim, "_newton_iteration", flaky_iteration)
    monkeypatch.setattr(optim, "_pql_loss_dynamic", lambda params, *args: params[0])

    params, result, _ = optim.run_pql_optimizer(
        _opts(maxiter=2), jnp.array([0.0]), lambda x: x[0], ()
    )

    assert float(params[0]) == pytest.approx(2.0)
    assert result.success is True
    assert result.nit == 2

    monkeypatch.setattr(
        optim,
        "_newton_iteration",
        lambda opts, params, damping, dynamic_args: (_ for _ in ()).throw(
            KeyboardInterrupt()
        ),
    )
    with pytest.raises(KeyboardInterrupt):
        optim.run_pql_optimizer(_opts(maxiter=1), jnp.array([0.0]), lambda x: x[0], ())
