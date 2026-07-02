"""Package entry point for calibrating OrthoGLMM solver outputs."""

from __future__ import annotations

from orthoglmm.script_entrypoint import configure_jax_cache
from orthoglmm_script_impl.calibrate import build_parser, main as run_calibrate

__all__ = ["build_parser", "main", "run_calibrate"]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_jax_cache()
    run_calibrate(args)


if __name__ == "__main__":
    main()
