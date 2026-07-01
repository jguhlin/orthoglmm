"""Core fixed-covariance PQL/Laplace GLMM fit orchestration."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

from orthoglmm.solver_finalize import (  # noqa: E402
    SolverFinalizationRequest,
    finalize_solver_result,
)
from orthoglmm.solver_fit import (  # noqa: E402
    FitInputRequest,
    initialize_fit_state,
    prepare_fit_inputs,
    run_pql_outer_loop,
)
from orthoglmm.solver_types import SolverOptions, SolverResult  # noqa: E402

Array = jax.Array
Family = Literal["bernoulli", "poisson"]


def fit_glmm_laplace(
    x_pheno: Array | np.ndarray,
    y: Array | np.ndarray,
    L_phylo: Array | np.ndarray,
    *,
    offset: Optional[Array | np.ndarray] = None,
    covariates: Optional[Array | np.ndarray] = None,
    weights: Optional[Array | np.ndarray] = None,
    mask: Optional[Array | np.ndarray] = None,
    family: Family = "bernoulli",
    options: SolverOptions | None = None,
) -> SolverResult:
    """Fit the deterministic GLMM (Laplace/PQL) for a single orthogroup."""

    opts = options or SolverOptions()
    prepared = prepare_fit_inputs(
        FitInputRequest(
            x_pheno=x_pheno,
            y=y,
            L_phylo=L_phylo,
            offset=offset,
            covariates=covariates,
            weights=weights,
            mask=mask,
            opts=opts,
        )
    )
    initial = initialize_fit_state(prepared, family, opts)
    pql_fit = run_pql_outer_loop(prepared, initial, family, opts)
    return finalize_solver_result(
        SolverFinalizationRequest(
            prepared=prepared,
            initial=initial,
            pql_fit=pql_fit,
            family=family,
            opts=opts,
        )
    )
