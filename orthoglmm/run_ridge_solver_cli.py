"""Package entry point for the deterministic OrthoGLMM solver."""

from __future__ import annotations

from orthoglmm.script_entrypoint import (
    configure_jax_cache,
    configure_line_buffered_stdout,
)
from orthoglmm_script_impl.run_ridge_solver import build_parser, main as run_solver

__all__ = ["build_parser", "main", "run_solver"]


def _configure_solver_runtime() -> None:
    configure_line_buffered_stdout()
    jax_cache = configure_jax_cache()
    print(f"[solver] JAX persistent cache: {jax_cache}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _configure_solver_runtime()
    run_solver(args)


if __name__ == "__main__":
    main()
