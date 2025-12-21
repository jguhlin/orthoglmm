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
    "SolverOptions",
    "SolverResult",
    "assemble_design_matrix",
    "get_bridge_weights",
    "fit_glmm_laplace",
    "solve_glmm_robust",
    "pad_to_length",
    "simple_smoke_test",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        from . import solver as _solver

        return getattr(_solver, name)
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS))
