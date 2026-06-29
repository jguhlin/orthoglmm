"""Task-manifest helpers for solver-null calibration wrappers."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterable

import pandas as pd

from orthoglmm.provenance import git_state, hash_jsonable, sha256_file


MANIFEST_VERSION = "solver_null_manifest_v1"
_CALIBRATE_MODULE_NAME = "orthoglmm_calibrate_script"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_calibrate_module() -> ModuleType:
    path = _repo_root() / "scripts" / "calibrate.py"
    existing = sys.modules.get(_CALIBRATE_MODULE_NAME)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(_CALIBRATE_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load calibration script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_CALIBRATE_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def normalize_forwarded_args(args: Iterable[str]) -> list[str]:
    out = list(args)
    if out and out[0] == "--":
        out = out[1:]
    return out


def parse_calibrate_args(args: Iterable[str]) -> argparse.Namespace:
    module = load_calibrate_module()
    parsed = module.build_parser().parse_args(normalize_forwarded_args(args))
    if parsed.calibration_backend != "solver_permutation":
        raise ValueError(
            "Task manifests currently require --calibration-backend solver_permutation"
        )
    parsed.solver_null_task = "fit"
    return parsed


def _path_hashes(paths: Iterable[str | Path]) -> dict[str, str | None]:
    return {str(path): sha256_file(path) for path in paths if path}


def _args_payload(args: argparse.Namespace) -> dict[str, object]:
    payload = vars(args).copy()
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    return payload


def _chunk_output_path(output_dir: Path, chunk_index: int) -> Path:
    return output_dir / "chunks" / f"chunk{int(chunk_index)}.parquet"


def _read_result_table(module: ModuleType, path: str | Path) -> pd.DataFrame:
    """Read a genome-wide result table through the calibrator's table reader."""

    if hasattr(module, "_read_result_table"):
        return module._read_result_table(path)
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def write_solver_null_manifest(
    *,
    calibrate_args: Iterable[str],
    task_output_dir: str | Path,
) -> dict[str, Path]:
    """Build a solver-null task manifest without running solver tasks."""

    module = load_calibrate_module()
    args = parse_calibrate_args(calibrate_args)
    output_dir = Path(task_output_dir)
    chunk_dir = output_dir / "chunks"
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    args.solver_null_output_dir = str(chunk_dir)
    args.solver_null_output = None
    args.solver_null_chunk_indices = None
    args.resume = False

    df = module._ensure_test_mode_column(_read_result_table(module, args.genome_wide))
    prep = module._load_prep_bundle(args.prep_npz)
    module._apply_auto_rho(args, prep)
    module._validate_solver_permutation_args(args)
    state = module._solver_state(df, prep, args, include_nulls=True)
    total_task_count = module._solver_null_task_count(state)
    n_chunks = max(1, int(args.solver_null_n_chunks))
    chunk_indices = list(range(n_chunks))
    input_paths = module._solver_fit_input_paths(args)
    outputs = {
        int(idx): str(_chunk_output_path(output_dir, idx)) for idx in chunk_indices
    }

    task_rows = []
    for task_index, task in enumerate(module._iter_solver_null_tasks(state)):
        chunk_index = int(task_index % n_chunks)
        task_rows.append(
            {
                "task_index": int(task_index),
                "chunk_index": chunk_index,
                "feature_id": str(task.get("og_id", "")),
                "mode": str(task.get("mode", "")),
                "bin_id": str(task.get("bin_id", "")),
                "perm_index": int(task.get("perm_index", -1)),
                "output_path": outputs[chunk_index],
                "settings_hash": state["settings_hash"],
            }
        )
    task_table = output_dir / "tasks.parquet"
    pd.DataFrame(task_rows).to_parquet(task_table, index=False)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "settings_hash": state["settings_hash"],
        "settings": state["settings_payload"],
        "calibrate_args": _args_payload(args),
        "forwarded_calibrate_args": normalize_forwarded_args(calibrate_args),
        "input_hashes": _path_hashes(input_paths),
        "task_count_total": int(total_task_count),
        "n_chunks": int(n_chunks),
        "chunk_indices": chunk_indices,
        "chunk_outputs": outputs,
        "task_table": str(task_table),
        "output_dir": str(output_dir),
        "chunk_output_dir": str(chunk_dir),
        "task_manifest_hash": hash_jsonable(
            {
                "settings_hash": state["settings_hash"],
                "task_count_total": int(total_task_count),
                "n_chunks": int(n_chunks),
                "chunk_outputs": outputs,
            }
        ),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "pid": os.getpid(),
        },
        "git": git_state(_repo_root()),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return {"manifest": manifest_path, "task_table": task_table, "chunk_dir": chunk_dir}


def read_manifest(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported task manifest version: {path}")
    return payload


def chunk_indices_spec(indices: Iterable[int]) -> str:
    return ",".join(str(int(i)) for i in indices)


def parse_chunk_index_spec(spec: str | None, default: list[int]) -> list[int]:
    if spec is None or str(spec).strip() == "":
        return default
    module = load_calibrate_module()
    return module._parse_solver_null_chunk_indices(str(spec))


def args_from_manifest(manifest: dict) -> argparse.Namespace:
    args = argparse.Namespace(**manifest["calibrate_args"])
    return args


def validate_manifest_inputs(manifest: dict) -> None:
    observed = _path_hashes(manifest.get("input_hashes", {}).keys())
    expected = manifest.get("input_hashes", {})
    mismatches = {
        path: {"expected": expected.get(path), "observed": observed.get(path)}
        for path in expected
        if expected.get(path) != observed.get(path)
    }
    if mismatches:
        raise ValueError(f"Task manifest input hash mismatch: {mismatches}")


def run_manifest_fit(
    *,
    manifest_path: str | Path,
    chunk_indices: str | None = None,
    workers: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
) -> list[Path]:
    module = load_calibrate_module()
    manifest = read_manifest(manifest_path)
    validate_manifest_inputs(manifest)
    args = args_from_manifest(manifest)
    selected = parse_chunk_index_spec(chunk_indices, manifest["chunk_indices"])
    args.solver_null_task = "fit"
    args.solver_null_output_dir = manifest["chunk_output_dir"]
    args.solver_null_output = None
    args.solver_null_chunk_indices = chunk_indices_spec(selected)
    args.solver_null_workers = int(workers or args.solver_null_workers or 1)
    args.resume = bool(resume)
    if dry_run:
        return [Path(manifest["chunk_outputs"][str(int(idx))]) for idx in selected]
    df = module._ensure_test_mode_column(_read_result_table(module, args.genome_wide))
    prep = module._load_prep_bundle(args.prep_npz)
    module._apply_auto_rho(args, prep)
    written = module._write_solver_null_fit(df, prep, args)
    return [Path(p) for p in (written if isinstance(written, list) else [written])]


def manifest_chunk_paths(manifest: dict) -> list[Path]:
    return [
        Path(manifest["chunk_outputs"][str(int(idx))])
        for idx in manifest.get("chunk_indices", [])
    ]


def merge_manifest_nulls(
    *,
    manifest_path: str | Path,
    out: str | Path,
) -> Path:
    module = load_calibrate_module()
    manifest = read_manifest(manifest_path)
    args = args_from_manifest(manifest)
    df = module._ensure_test_mode_column(_read_result_table(module, args.genome_wide))
    prep = module._load_prep_bundle(args.prep_npz)
    module._apply_auto_rho(args, prep)
    state = module._solver_state(
        df,
        prep,
        args,
        include_nulls=False,
    )
    expected_hashes = module._solver_apply_expected_hashes(args, state)
    frames = []
    for path in manifest_chunk_paths(manifest):
        shard = module._read_solver_null_shard(path)
        module._validate_solver_null_shard(shard, path, expected_hashes)
        frames.append(shard)
    merged = pd.concat(frames, ignore_index=True)
    sort_cols = [
        c
        for c in ["task_index", "mode", "bin_id", "orthogroup_id", "perm_index"]
        if c in merged.columns
    ]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        merged.to_csv(out_path, index=False)
    else:
        merged.to_parquet(out_path, index=False)
    meta_path = out_path.with_suffix(out_path.suffix + ".json")
    meta_path.write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "settings_hash": manifest["settings_hash"],
                "row_count": int(len(merged)),
                "input_chunks": [str(p) for p in manifest_chunk_paths(manifest)],
                "output_hash_sha256": sha256_file(out_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path
