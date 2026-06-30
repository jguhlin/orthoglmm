"""Environment and configuration checks for the consolidated tools CLI."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orthoglmm.node_scan_cli import (
    NODE_SCAN_CONFIG_ARG_NAMES,
    NODE_SCAN_CONTROL_ARGS,
    NODE_SCAN_RUN_ARG_NAMES,
)
from orthoglmm.sequence_triage_cli import (
    SEQUENCE_TRIAGE_ARG_NAMES,
    SEQUENCE_TRIAGE_CONTROL_ARGS,
)
from orthoglmm.tools_config import load_config_file


def _doctor_status(label: str, ok: bool, detail: str = "") -> str:
    status = "OK" if ok else "FAIL"
    return f"[{status}] {label}" + (f" - {detail}" if detail else "")


def _doctor_warn(label: str, detail: str = "") -> str:
    return f"[WARN] {label}" + (f" - {detail}" if detail else "")


def _doctor_validate_sequence_config(path: str | Path) -> None:
    config = load_config_file(path)
    allowed = set(SEQUENCE_TRIAGE_ARG_NAMES) | SEQUENCE_TRIAGE_CONTROL_ARGS
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_node_config(path: str | Path) -> None:
    config = load_config_file(path)
    allowed = (
        set(NODE_SCAN_CONFIG_ARG_NAMES)
        | set(NODE_SCAN_RUN_ARG_NAMES)
        | NODE_SCAN_CONTROL_ARGS
    )
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_pipeline_config(path: str | Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    spec = importlib.util.spec_from_file_location(
        "_orthoglmm_doctor_pipeline", script_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_pipeline_config(path)


def cmd_doctor(
    args: Any,
    *,
    command_finder: Callable[[str], str | None] = shutil.which,
) -> None:
    failures = 0
    warnings_count = 0
    print("OrthoGLMM doctor")

    for module in ("numpy", "pandas", "scipy", "dendropy", "jax"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures += 1
            print(_doctor_status(f"python module {module}", False, str(exc)))
        else:
            print(_doctor_status(f"python module {module}", True))

    try:
        importlib.import_module("pyarrow")
    except Exception as exc:
        warnings_count += 1
        print(_doctor_warn("optional python module pyarrow", str(exc)))
    else:
        print(_doctor_status("optional python module pyarrow", True))

    for command in ("diamond", "mafft", "mmseqs", "mcl"):
        path = command_finder(command)
        if path:
            print(_doctor_status(f"optional command {command}", True, path))
        else:
            warnings_count += 1
            print(_doctor_warn(f"optional command {command}", "not found in PATH"))

    config_checks = [
        ("pipeline config", args.pipeline_config, _doctor_validate_pipeline_config),
        ("sequence config", args.sequence_config, _doctor_validate_sequence_config),
        ("node config", args.node_config, _doctor_validate_node_config),
    ]
    for label, path, validator in config_checks:
        if not path:
            continue
        try:
            validator(path)
        except Exception as exc:
            failures += 1
            print(_doctor_status(label, False, str(exc)))
        else:
            print(_doctor_status(label, True, str(path)))

    if failures:
        raise SystemExit(1)
    if warnings_count and args.strict:
        raise SystemExit(1)
