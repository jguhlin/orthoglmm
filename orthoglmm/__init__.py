"""
OrthoGLMM: Orthogonal Generalized Linear Mixed Models
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "SolverOptions",
    "SolverResult",
    "assemble_design_matrix",
    "get_bridge_weights",
    "fit_glmm_laplace",
    "solve_glmm_robust",
    "pad_to_length",
    "simple_smoke_test",
]


_LAZY_EXPORTS = {
    "SolverOptions": ("orthoglmm.solver_types", "SolverOptions"),
    "SolverResult": ("orthoglmm.solver_types", "SolverResult"),
    "assemble_design_matrix": ("orthoglmm.solver_utils", "assemble_design_matrix"),
    "get_bridge_weights": ("orthoglmm.solver_utils", "get_bridge_weights"),
    "fit_glmm_laplace": ("orthoglmm.solver_core", "fit_glmm_laplace"),
    "solve_glmm_robust": ("orthoglmm.solver_robust", "solve_glmm_robust"),
    "pad_to_length": ("orthoglmm.solver_smoke", "pad_to_length"),
    "simple_smoke_test": ("orthoglmm.solver_smoke", "simple_smoke_test"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        from importlib import import_module

        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS))
