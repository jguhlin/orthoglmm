"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
from importlib import import_module
import shutil
import sys


_EXPORT_MODULES = (
    "orthoglmm.node_scan_cli",
    "orthoglmm.sequence_triage_cli",
    "orthoglmm.tools_tree",
    "orthoglmm.tools_null_depth",
    "orthoglmm.tools_calibration",
    "orthoglmm.tools_scan",
    "orthoglmm.tools_trait",
    "orthoglmm.tools_summary",
    "orthoglmm.tools_tasks",
    "orthoglmm.tools_meta",
)

_EXPORT_ALIASES = {
    "_NODE_SCAN_CONFIG_ARG_NAMES": (
        "orthoglmm.node_scan_cli",
        "NODE_SCAN_CONFIG_ARG_NAMES",
    ),
    "_NODE_SCAN_CONTROL_ARGS": ("orthoglmm.node_scan_cli", "NODE_SCAN_CONTROL_ARGS"),
    "_NODE_SCAN_DEFAULTS": ("orthoglmm.node_scan_cli", "NODE_SCAN_DEFAULTS"),
    "_NODE_SCAN_RUN_ARG_NAMES": (
        "orthoglmm.node_scan_cli",
        "NODE_SCAN_RUN_ARG_NAMES",
    ),
    "_apply_node_scan_outdir": ("orthoglmm.node_scan_cli", "apply_node_scan_outdir"),
    "_discover_node_scan_orthofinder_paths": (
        "orthoglmm.node_scan_cli",
        "discover_node_scan_orthofinder_paths",
    ),
    "_node_scan_config_from_args": (
        "orthoglmm.node_scan_cli",
        "node_scan_config_from_args",
    ),
    "_node_scan_template": ("orthoglmm.node_scan_cli", "node_scan_template"),
    "_prepare_node_scan_args": ("orthoglmm.node_scan_cli", "prepare_node_scan_args"),
    "_resolved_node_scan_config": (
        "orthoglmm.node_scan_cli",
        "resolved_node_scan_config",
    ),
    "_run_node_scan_for_task": ("orthoglmm.node_scan_cli", "run_node_scan_for_task"),
    "_validate_node_scan_args": ("orthoglmm.node_scan_cli", "validate_node_scan_args"),
    "_SEQUENCE_TRIAGE_ARG_NAMES": (
        "orthoglmm.sequence_triage_cli",
        "SEQUENCE_TRIAGE_ARG_NAMES",
    ),
    "_SEQUENCE_TRIAGE_CONTROL_ARGS": (
        "orthoglmm.sequence_triage_cli",
        "SEQUENCE_TRIAGE_CONTROL_ARGS",
    ),
    "_SEQUENCE_TRIAGE_DEFAULTS": (
        "orthoglmm.sequence_triage_cli",
        "SEQUENCE_TRIAGE_DEFAULTS",
    ),
    "_SEQUENCE_TRIAGE_REQUIRED_ARGS": (
        "orthoglmm.sequence_triage_cli",
        "SEQUENCE_TRIAGE_REQUIRED_ARGS",
    ),
    "_apply_sequence_triage_outdir": (
        "orthoglmm.sequence_triage_cli",
        "apply_sequence_triage_outdir",
    ),
    "_discover_sequence_triage_orthofinder_paths": (
        "orthoglmm.sequence_triage_cli",
        "discover_sequence_triage_orthofinder_paths",
    ),
    "_prepare_sequence_triage_args": (
        "orthoglmm.sequence_triage_cli",
        "prepare_sequence_triage_args",
    ),
    "_resolved_sequence_triage_config": (
        "orthoglmm.sequence_triage_cli",
        "resolved_sequence_triage_config",
    ),
    "_sequence_triage_kwargs": (
        "orthoglmm.sequence_triage_cli",
        "sequence_triage_kwargs",
    ),
    "_sequence_triage_template": (
        "orthoglmm.sequence_triage_cli",
        "sequence_triage_template",
    ),
}


def __getattr__(name: str):
    if name in _EXPORT_ALIASES:
        module_name, real_name = _EXPORT_ALIASES[name]
        value = getattr(import_module(module_name), real_name)
        globals()[name] = value
        return value
    for module_name in _EXPORT_MODULES:
        module = import_module(module_name)
        try:
            value = getattr(module, name)
        except AttributeError:
            continue
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------- doctor ----------------------------------


def cmd_doctor(args: argparse.Namespace) -> None:
    from orthoglmm.tools_doctor import cmd_doctor as _cmd_doctor

    _cmd_doctor(args, command_finder=shutil.which)


def build_parser() -> argparse.ArgumentParser:
    from orthoglmm.tools_parser import build_parser as _build_parser

    return _build_parser(sys.modules[__name__])


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
