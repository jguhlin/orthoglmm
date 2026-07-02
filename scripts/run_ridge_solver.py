"""Executable wrapper for the ridge-solver script implementation."""

from __future__ import annotations

if __package__ in {None, ""}:
    from _bootstrap import add_repo_root

    add_repo_root(__file__)

from orthoglmm.script_entrypoint import (
    configure_jax_cache,
    configure_line_buffered_stdout,
    export_script_impl,
)


export_script_impl("orthoglmm_script_impl.run_ridge_solver", globals())


def _configure_solver_runtime() -> None:
    configure_line_buffered_stdout()
    jax_cache = configure_jax_cache()
    print(f"[solver] JAX persistent cache: {jax_cache}")


if __name__ == "__main__":
    args = globals()["build_parser"]().parse_args()
    _configure_solver_runtime()
    globals()["main"](args)
