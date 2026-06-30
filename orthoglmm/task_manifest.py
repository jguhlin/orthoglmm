"""Task-manifest helpers for solver-null calibration wrappers."""

from __future__ import annotations

import argparse
import math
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
                "_pool_key": module._pool_key_for_solver_task(state, task),
                "perm_index": int(task.get("perm_index", -1)),
                "output_path": outputs[chunk_index],
                "settings_hash": state["settings_hash"],
                "compatibility_hash": state.get("compatibility_hash"),
            }
        )
    task_table = output_dir / "tasks.parquet"
    pd.DataFrame(task_rows).to_parquet(task_table, index=False)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "settings_hash": state["settings_hash"],
        "compatibility_hash": state.get("compatibility_hash"),
        "settings": state["settings_payload"],
        "compatibility_settings": state.get("compatibility_payload"),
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
                "compatibility_hash": state.get("compatibility_hash"),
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
    expected_compatibility_hashes = module._solver_apply_expected_compatibility_hashes(
        args, state
    )
    frames = []
    for path in manifest_chunk_paths(manifest):
        shard = module._read_solver_null_shard(path)
        module._validate_solver_null_shard(
            shard, path, expected_hashes, expected_compatibility_hashes
        )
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
                "compatibility_hash": manifest.get("compatibility_hash"),
                "row_count": int(len(merged)),
                "input_chunks": [str(p) for p in manifest_chunk_paths(manifest)],
                "output_hash_sha256": sha256_file(out_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def _read_table_auto(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def _adaptive_raw_rank_column(df: pd.DataFrame, requested: str = "auto") -> str:
    if requested != "auto":
        if requested not in df.columns:
            raise ValueError(f"Requested raw rank column is missing: {requested}")
        return requested
    for col in [
        "score_p_empirical",
        "score_p_spa",
        "score_p_asymptotic",
        "wald_p",
        "p_value",
        "z_score",
    ]:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            return col
    raise ValueError("No usable raw score/Wald ranking column found")


def _result_pool_key(mode: object, calibration_bin: object) -> str | None:
    mode_name = str(mode)
    if pd.isna(calibration_bin):
        return None
    label = str(calibration_bin)
    if not label or label == "unavailable" or label.endswith(":unavailable"):
        return None
    if label == "global" or label.endswith(":global") or "global_fallback" in label:
        return f"{mode_name}:global"
    prefix = f"{mode_name}:"
    if label.startswith(prefix):
        return f"{mode_name}:{label[len(prefix):].split(':', 1)[0]}"
    return f"{mode_name}:{label.split(':', 1)[0]}"


def _task_pool_key(module: ModuleType, manifest: dict, row: pd.Series) -> str:
    mode_name = str(row["mode"])
    resolved_binning = str(manifest.get("settings", {}).get("resolved_binning", ""))
    if resolved_binning == "global" or (
        resolved_binning == "hybrid" and not module.is_presence_mode(mode_name)
    ):
        return f"{mode_name}:global"
    return f"{mode_name}:{row['bin_id']}"


def _set_cli_option(argv: list[str], flag: str, value: object) -> list[str]:
    out: list[str] = []
    skip = False
    for idx, item in enumerate(argv):
        if skip:
            skip = False
            continue
        if item == flag:
            skip = idx + 1 < len(argv)
            continue
        out.append(item)
    out.extend([flag, str(value)])
    return out


def _adaptive_target_pool_size(
    *,
    target_fdr: float,
    rank: int,
    n_testable: int,
    max_null_pool_size: int,
    safety_margin: float,
) -> int:
    target_p = float(target_fdr) * float(rank) / float(max(int(n_testable), 1))
    if target_p <= 0.0:
        return 0
    required_pool = int(math.ceil(1.0 / target_p) - 1)
    return int(
        min(
            int(max_null_pool_size),
            math.ceil(required_pool * (1.0 + float(safety_margin))),
        )
    )


def plan_adaptive_nulls(
    *,
    results: str | Path,
    task_manifest: str | Path,
    task_output_dir: str | Path,
    target_fdr: float = 0.05,
    target_resolved_hits: int = 1000,
    max_null_pool_size: int = 50000,
    safety_margin: float = 0.05,
    raw_rank_col: str = "auto",
    seed_offset: int = 1_000_003,
) -> dict[str, Path | None]:
    """Plan an additional solver-null manifest for under-resolved result pools."""

    if not (0.0 < float(target_fdr) <= 1.0):
        raise ValueError("target_fdr must be in (0, 1]")
    if int(target_resolved_hits) <= 0:
        raise ValueError("target_resolved_hits must be positive")
    if int(max_null_pool_size) <= 0:
        raise ValueError("max_null_pool_size must be positive")
    if float(safety_margin) < 0.0:
        raise ValueError("safety_margin must be non-negative")

    module = load_calibrate_module()
    manifest = read_manifest(task_manifest)
    df = _read_table_auto(results)
    required_cols = {"test_mode", "calibration_bin", "calibration_null_pool_size"}
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        raise ValueError(f"Adaptive null planning requires columns: {missing}")

    rank_col = _adaptive_raw_rank_column(df, raw_rank_col)
    work = df.copy()
    testable = (
        module._result_testable_mask(work)
        if hasattr(module, "_result_testable_mask")
        else pd.Series(True, index=work.index)
    )
    work = work.loc[testable].copy()
    work["_pool_key"] = [
        _result_pool_key(mode, cal_bin)
        for mode, cal_bin in zip(work["test_mode"], work["calibration_bin"])
    ]
    work = work.loc[work["_pool_key"].notna()].copy()
    work["_pool_size"] = pd.to_numeric(
        work["calibration_null_pool_size"], errors="coerce"
    )
    rank_values = pd.to_numeric(work[rank_col], errors="coerce")
    if rank_col == "z_score" or rank_col.endswith("_z"):
        work["_rank_value"] = -rank_values.abs()
    else:
        work["_rank_value"] = rank_values
    work = work.loc[
        _finite_numeric_mask(work["_pool_size"])
        & _finite_numeric_mask(work["_rank_value"])
    ]
    if work.empty:
        raise ValueError("No finite rows available for adaptive null planning")

    tasks = pd.read_parquet(manifest["task_table"])
    tasks["_pool_key"] = tasks.apply(
        lambda row: _task_pool_key(module, manifest, row), axis=1
    )
    reps_per_perm = (
        tasks.groupby(["_pool_key", "perm_index"], dropna=False)
        .size()
        .groupby(level=0)
        .max()
        .astype(int)
        .to_dict()
    )

    pool_rows: dict[str, dict[str, object]] = {}
    target_hits = int(target_resolved_hits)
    for mode_name, sub in work.groupby("test_mode", sort=True):
        ranked = sub.sort_values(["_rank_value", "_pool_key"], na_position="last")
        m_mode = max(int(len(sub)), 1)
        for rank, (_, row) in enumerate(ranked.head(target_hits).iterrows(), start=1):
            target_pool = _adaptive_target_pool_size(
                target_fdr=float(target_fdr),
                rank=rank,
                n_testable=m_mode,
                max_null_pool_size=int(max_null_pool_size),
                safety_margin=float(safety_margin),
            )
            pool_key = str(row["_pool_key"])
            current_pool = int(max(0, math.floor(float(row["_pool_size"]))))
            reps = int(reps_per_perm.get(pool_key, 0))
            if reps <= 0 or target_pool <= current_pool:
                continue
            additional_pool = target_pool - current_pool
            additional_perms = int(math.ceil(additional_pool / reps))
            if additional_perms <= 0:
                continue
            existing = pool_rows.get(pool_key)
            payload = {
                "pool_key": pool_key,
                "mode": str(mode_name),
                "bin_id": pool_key.split(":", 1)[1],
                "current_pool_size": current_pool,
                "target_pool_size": target_pool,
                "additional_pool_size": additional_pool,
                "representatives_per_perm": reps,
                "additional_perms": additional_perms,
                "target_fdr": float(target_fdr),
                "trigger_rank": int(rank),
                "trigger_rank_col": rank_col,
                "trigger_rank_value": float(row["_rank_value"]),
            }
            if existing is None or additional_perms > int(existing["additional_perms"]):
                pool_rows[pool_key] = payload

    output_dir = Path(task_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = output_dir / "adaptive_pool_targets.csv"
    targets_df = pd.DataFrame(sorted(pool_rows.values(), key=lambda x: x["pool_key"]))
    targets_df.to_csv(targets_path, index=False)

    pool_plan = {
        "version": "adaptive_null_pool_plan_v1",
        "source_results": str(results),
        "source_task_manifest": str(task_manifest),
        "rank_column": rank_col,
        "target_fdr": float(target_fdr),
        "target_resolved_hits": int(target_resolved_hits),
        "max_null_pool_size": int(max_null_pool_size),
        "safety_margin": float(safety_margin),
        "null_seed_offset": int(seed_offset),
        "pools": pool_rows,
    }
    pool_plan_path = output_dir / "pool_plan.json"
    pool_plan_path.write_text(
        json.dumps(pool_plan, indent=2, sort_keys=True), encoding="utf-8"
    )

    if not pool_rows:
        return {
            "pool_plan": pool_plan_path,
            "pool_targets": targets_path,
            "manifest": None,
            "task_table": None,
            "chunk_dir": None,
        }

    base_args = list(manifest.get("forwarded_calibrate_args") or [])
    max_perms = max(int(row["additional_perms"]) for row in pool_rows.values())
    adaptive_args = _set_cli_option(base_args, "--solver-null-perms", max_perms)
    adaptive_args = _set_cli_option(
        adaptive_args, "--solver-null-pool-plan", pool_plan_path
    )
    outputs = write_solver_null_manifest(
        calibrate_args=adaptive_args,
        task_output_dir=output_dir,
    )
    return {
        "pool_plan": pool_plan_path,
        "pool_targets": targets_path,
        "manifest": outputs["manifest"],
        "task_table": outputs["task_table"],
        "chunk_dir": outputs["chunk_dir"],
    }


def _finite_numeric_mask(series: pd.Series):
    return (
        pd.Series(pd.to_numeric(series, errors="coerce")).map(math.isfinite).to_numpy()
    )
