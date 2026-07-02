"""Executable wrapper for the prepare-data script implementation."""

from __future__ import annotations

if __package__ in {None, ""}:
    from _bootstrap import add_repo_root

    add_repo_root(__file__)

from orthoglmm.script_entrypoint import export_script_impl


export_script_impl("orthoglmm_script_impl.prepare_data", globals())


if __name__ == "__main__":
    globals()["main"](globals()["build_parser"]().parse_args())
