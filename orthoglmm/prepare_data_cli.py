"""Package entry point for preparing OrthoGLMM trait bundles."""

from __future__ import annotations

from orthoglmm_script_impl.prepare_data import build_parser, main as run_prepare

__all__ = ["build_parser", "main", "run_prepare"]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_prepare(args)


if __name__ == "__main__":
    main()
