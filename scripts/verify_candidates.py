"""Executable wrapper for the candidate-verification implementation."""

from __future__ import annotations

import warnings

if __package__ in {None, ""}:
    from _bootstrap import add_repo_root

    add_repo_root(__file__)

from orthoglmm.script_entrypoint import export_script_impl


export_script_impl("orthoglmm_script_impl.verify_candidates", globals())


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    globals()["main"](globals()["build_parser"]().parse_args())
