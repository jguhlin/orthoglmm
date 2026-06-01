import importlib

import pytest

from orthoglmm import solver


def test_solver_facade_lazy_public_exports_resolve_to_focused_modules():
    assert solver.fit_glmm_laplace.__module__ == "orthoglmm.solver_core"
    assert solver.solve_glmm_robust.__module__ == "orthoglmm.solver_robust"
    assert solver.fit_glmm_laplace_elastic.__module__ == "orthoglmm.solver_elastic"
    assert solver.pad_to_length.__module__ == "orthoglmm.solver_smoke"
    assert solver.SolverOptions.__module__ == "orthoglmm.solver_types"


def test_solver_facade_legacy_private_exports_resolve_to_focused_modules():
    assert solver._pql_loss.__module__ == "orthoglmm.solver_pql"
    assert solver._run_firth_refit.__module__ == "orthoglmm.solver_firth"
    assert solver._warm_start.__module__ == "orthoglmm.solver_fallback"
    assert solver._safe_offset.__module__ == "orthoglmm.solver_utils"
    assert isinstance(solver._PHYLO_FACTOR_CACHE, dict)


def test_solver_facade_from_import_uses_module_getattr():
    module = importlib.import_module("orthoglmm.solver")
    imported = getattr(module, "calculate_neff_from_cov")

    assert imported is solver.calculate_neff_from_cov
    assert imported.__module__ == "orthoglmm.solver_utils"


def test_solver_facade_dir_all_and_unknown_attr():
    assert "fit_glmm_laplace" in solver.__all__
    assert "_pql_loss" in solver.__all__
    assert "Array" in dir(solver)

    with pytest.raises(AttributeError):
        getattr(solver, "not_a_solver_export")
