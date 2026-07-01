from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from orthoglmm.solver_finalize import (
    SolverFinalizationRequest,
    _safe_neff,
    _solver_message,
    finalize_solver_result,
)
from orthoglmm.solver_firth import FirthCorrection
from orthoglmm.solver_fit import InitialFitState, PqlFitState, PreparedFitInputs
from orthoglmm.solver_types import SolverOptions


def _prepared_inputs() -> PreparedFitInputs:
    x = jnp.array([0.0, 1.0, 0.0, 1.0], dtype=jnp.float64)
    y = jnp.array([0.0, 1.0, 0.0, 1.0], dtype=jnp.float64)
    return PreparedFitInputs(
        x=x,
        y=y,
        L=jnp.eye(4, dtype=jnp.float64),
        offset=jnp.zeros(4, dtype=jnp.float64),
        mask=jnp.ones(4, dtype=jnp.float64),
        covariates=None,
        covariates_dynamic=jnp.zeros((4, 0), dtype=jnp.float64),
        weights=jnp.ones(4, dtype=jnp.float64),
        n_covariates=0,
    )


def test_solver_message_appends_firth_status_only_when_present():
    assert _solver_message(SimpleNamespace(message="ok"), None) == "ok"
    assert _solver_message(SimpleNamespace(message="ok"), "firth_refit") == (
        "ok|firth_refit"
    )
    assert _solver_message(SimpleNamespace(message=""), "firth_refit") == "firth_refit"


def test_safe_neff_returns_identity_effective_sample_size():
    assert _safe_neff(_prepared_inputs()) == pytest.approx(4.0, rel=1e-6)


def test_safe_neff_handles_numerical_failures_without_swallowing_interrupts(
    monkeypatch,
):
    prepared = _prepared_inputs()
    monkeypatch.setattr(
        "orthoglmm.solver_finalize._calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(ValueError("bad covariance")),
    )
    assert _safe_neff(prepared) is None

    monkeypatch.setattr(
        "orthoglmm.solver_finalize._calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        _safe_neff(prepared)


def test_finalize_solver_result_forwards_prepared_state_to_firth(monkeypatch):
    captured = {}

    def fake_apply_firth_refit(request):
        captured["request"] = request
        return FirthCorrection(
            alpha=2.0,
            beta=3.0,
            se=0.4,
            z=7.5,
            wald_p=0.001,
            max_grad=0.2,
            status="firth_refit",
        )

    monkeypatch.setattr(
        "orthoglmm.solver_finalize.apply_firth_refit",
        fake_apply_firth_refit,
    )
    monkeypatch.setattr(
        "orthoglmm.solver_finalize._pql_grad_hess_dynamic",
        lambda params, *_args: (
            0.0,
            jnp.zeros_like(params),
            jnp.eye(params.shape[0], dtype=jnp.float64),
        ),
    )
    monkeypatch.setattr(
        "orthoglmm.solver_finalize.beta_variance_from_hessian",
        lambda _request: (0.25, True),
    )
    prepared = _prepared_inputs()
    initial = InitialFitState(
        warm_start=np.array([0.1, 0.2]),
        params=jnp.zeros(6, dtype=jnp.float64),
        ridge_lambda_cov=0.1,
        focal_ridge_lambda=1e-4,
    )
    pql_fit = PqlFitState(
        params=jnp.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
        optimizer_result=SimpleNamespace(success=True, nit=3, fun=1.25, message="ok"),
        dynamic_args=(),
    )

    result = finalize_solver_result(
        SolverFinalizationRequest(
            family="bernoulli",
            opts=SolverOptions(),
            prepared=prepared,
            initial=initial,
            pql_fit=pql_fit,
        )
    )

    assert result.alpha == 2.0
    assert result.beta == 3.0
    assert result.message == "ok|firth_refit"
    assert result.max_grad == 0.2
    assert captured["request"].data.x is prepared.x
    assert captured["request"].data.warm is initial.warm_start
    assert captured["request"].data.n_cov == 0
    assert captured["request"].stats.beta_hat == pytest.approx(0.2)
