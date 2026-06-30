from __future__ import annotations

import scripts.run_ridge_solver as run_ridge_solver
from orthoglmm.solver_cli import build_parser


def test_run_ridge_solver_entrypoint_uses_package_parser():
    assert run_ridge_solver.build_parser is build_parser
    assert callable(run_ridge_solver.main)
