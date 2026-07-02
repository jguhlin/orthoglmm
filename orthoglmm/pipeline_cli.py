"""Package entry point for the one-command OrthoGLMM pipeline."""

from __future__ import annotations

from orthoglmm_script_impl.run_pipeline import (
    apply_pipeline_defaults,
    build_calibrate_command,
    build_parser,
    build_prepare_command,
    build_qq_command,
    build_solver_command,
    load_pipeline_config,
    main,
    parse_pipeline_args,
    pipeline_config_template,
    run_one_trait,
    validate_pipeline_args,
    write_pipeline_config_template,
)

__all__ = [
    "apply_pipeline_defaults",
    "build_calibrate_command",
    "build_parser",
    "build_prepare_command",
    "build_qq_command",
    "build_solver_command",
    "load_pipeline_config",
    "main",
    "parse_pipeline_args",
    "pipeline_config_template",
    "run_one_trait",
    "validate_pipeline_args",
    "write_pipeline_config_template",
]


if __name__ == "__main__":
    main()
