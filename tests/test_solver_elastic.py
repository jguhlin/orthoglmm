from pathlib import Path

import numpy as np
import pytest

from orthoglmm.elastic_phylo import ElasticPhyloKernel
from orthoglmm.solver_elastic import (
    ElasticNewtonState,
    ElasticSolverCall,
    _elastic_beta_variance,
    _elastic_newton_iteration,
    fit_glmm_laplace_elastic,
)
from orthoglmm.solver_types import SolverOptions


def _kernel(tmp_path: Path) -> ElasticPhyloKernel:
    tree_path = tmp_path / "tiny.nwk"
    tree_path.write_text("(A:0.1,B:0.1,C:0.1);")
    return ElasticPhyloKernel(tree_path)


def test_elastic_solver_accepts_request_object_and_dimension_guard(tmp_path):
    kernel = _kernel(tmp_path)
    x = np.linspace(-1.0, 1.0, kernel.n_nodes)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)[: kernel.n_nodes]
    call = ElasticSolverCall(
        x_pheno=x,
        y=y,
        elastic_kernel=kernel,
        options=SolverOptions(max_pql_dim=3),
    )

    with pytest.raises(ValueError, match="Elastic solver parameter dimension"):
        fit_glmm_laplace_elastic(call)


def test_elastic_solver_rejects_mixed_request_and_positional_args(tmp_path):
    kernel = _kernel(tmp_path)
    x = np.linspace(-1.0, 1.0, kernel.n_nodes)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)[: kernel.n_nodes]
    call = ElasticSolverCall(x_pheno=x, y=y, elastic_kernel=kernel)

    with pytest.raises(TypeError, match="ElasticSolverCall cannot be combined"):
        fit_glmm_laplace_elastic(call, y)


def test_elastic_solver_rejects_unknown_keyword(tmp_path):
    kernel = _kernel(tmp_path)
    x = np.linspace(-1.0, 1.0, kernel.n_nodes)
    y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)[: kernel.n_nodes]

    with pytest.raises(TypeError, match="unexpected keyword"):
        fit_glmm_laplace_elastic(x, y, kernel, typo=True)


def test_elastic_beta_variance_handles_numeric_failures_not_interrupts():
    opts = SolverOptions()
    best = np.array([0.0, 1.0], dtype=float)

    hessian_ok, var_beta = _elastic_beta_variance(
        best,
        lambda _params: (_ for _ in ()).throw(ValueError("singular")),
        opts,
    )
    assert not hessian_ok
    assert np.isnan(var_beta)

    with pytest.raises(KeyboardInterrupt):
        _elastic_beta_variance(
            best,
            lambda _params: (_ for _ in ()).throw(KeyboardInterrupt()),
            opts,
        )


def test_elastic_newton_iteration_handles_numeric_failures_not_interrupts():
    opts = SolverOptions()
    params = np.array([0.0, 1.0], dtype=float)

    def loss_fn(_params):
        return 0.0

    next_params, next_damping, converged = _elastic_newton_iteration(
        lambda *_args: (_ for _ in ()).throw(ValueError("singular")),
        loss_fn,
        ElasticNewtonState(params, 2.0),
        opts,
    )
    np.testing.assert_allclose(next_params, params)
    assert next_damping == pytest.approx(20.0)
    assert not converged

    with pytest.raises(KeyboardInterrupt):
        _elastic_newton_iteration(
            lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()),
            loss_fn,
            ElasticNewtonState(params, 2.0),
            opts,
        )
