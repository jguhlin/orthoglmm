"""Executable wrapper for the elastic-solver script implementation."""

from __future__ import annotations

from pathlib import Path


_IMPL = (
    Path(__file__).resolve().parents[1]
    / "orthoglmm_script_impl"
    / "run_elastic_solver.py"
)

exec(compile(_IMPL.read_text(encoding="utf-8"), str(_IMPL), "exec"), globals())
