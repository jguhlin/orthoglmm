from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from orthoglmm.solver_fit import FitInputRequest, _estimate_raw_neff, prepare_fit_inputs
from orthoglmm.solver_types import SolverOptions


def test_estimate_raw_neff_handles_numerical_failures_without_swallowing_interrupts(
    monkeypatch,
):
    L = jnp.eye(3, dtype=jnp.float64)
    monkeypatch.setattr(
        "orthoglmm.solver_fit._calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(ValueError("bad covariance")),
    )
    assert _estimate_raw_neff(L, 3) == 3.0

    monkeypatch.setattr(
        "orthoglmm.solver_fit._calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        _estimate_raw_neff(L, 3)


def test_prepare_fit_inputs_standardizes_and_builds_empty_covariate_matrix():
    prepared = prepare_fit_inputs(
        FitInputRequest(
            x_pheno=np.array([1.0, 2.0, 3.0, 4.0]),
            y=np.array([0.0, 1.0, 0.0, 1.0]),
            L_phylo=np.eye(4),
            offset=None,
            covariates=None,
            weights=None,
            mask=np.ones(4),
            opts=SolverOptions(standardize=True, compact_if_neff_lt=0.0),
        )
    )

    assert prepared.x.shape == (4,)
    assert prepared.L.shape == (4, 4)
    assert prepared.n_covariates == 0
    assert prepared.covariates is None
    assert prepared.covariates_dynamic.shape == (4, 0)
    assert float(jnp.mean(prepared.x)) == pytest.approx(0.0, abs=1e-12)
