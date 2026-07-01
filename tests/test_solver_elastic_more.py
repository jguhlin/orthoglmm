from pathlib import Path
import tempfile

import numpy as np
import pytest

from orthoglmm.elastic_phylo import ElasticPhyloKernel
from orthoglmm.solver_elastic import fit_glmm_laplace_elastic
from orthoglmm.solver_types import ElasticSolverResult, SolverOptions


def test_elastic_solver_raises_before_dense_hessian_when_dimension_exceeds_guard():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write("(A:0.1,B:0.1,C:0.1);")
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)
        x = np.linspace(-1.0, 1.0, kernel.n_nodes)
        y = np.array([0.0, 1.0, 0.0, 1.0], dtype=float)[: kernel.n_nodes]
        opts = SolverOptions(max_pql_dim=3)

        with pytest.raises(ValueError, match="Elastic solver parameter dimension"):
            fit_glmm_laplace_elastic(x, y, kernel, options=opts)
    finally:
        Path(tree_path).unlink(missing_ok=True)


def test_elastic_solver_returns_solver_result_fields_on_tiny_tree():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write("(A:0.1,B:0.1);")
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)
        x = np.linspace(-1.0, 1.0, kernel.n_nodes)
        y = np.array([0.0, 1.0, 0.0], dtype=float)[: kernel.n_nodes]
        opts = SolverOptions(maxiter=1, use_newton=False, max_pql_dim=64)

        res = fit_glmm_laplace_elastic(x, y, kernel, options=opts)

        assert isinstance(res, ElasticSolverResult)
        assert np.isfinite(res.beta) or np.isnan(res.beta)
        assert hasattr(res, "sigma_phylo")
        assert hasattr(res, "wald_p")
        assert len(res.branch_scalars) == kernel.n_branches
    finally:
        Path(tree_path).unlink(missing_ok=True)
