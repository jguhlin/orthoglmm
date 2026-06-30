"""Summary and version command helpers for orthoglmm.tools."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.provenance import git_state
from orthoglmm.tools_null_depth import _read_table_auto, _value_counts


def cmd_summarize_og(args: argparse.Namespace) -> None:
    try:
        import summarize_result as _sr
    except Exception as e:
        raise SystemExit(f"Could not import summarize_result.py from repo root: {e}")
    try:
        obj = json.loads(Path(args.json_file).read_text())
    except Exception as e:
        raise SystemExit(f"Failed to read JSON: {e}")
    txt = _sr.summarize(
        obj,
        alpha=args.alpha,
        emp_alpha=args.emp_alpha,
        markdown=args.markdown,
        metrics_csv=args.metrics_csv,
    )
    print(txt)


def _orthoglmm_version() -> str:
    try:
        from importlib.metadata import version

        return version("orthoglmm")
    except Exception:
        return "unknown"


def cmd_version(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    git = git_state(repo_root)
    print(f"orthoglmm { _orthoglmm_version() }")
    print(f"python {platform.python_version()}")
    if git.get("head"):
        dirty = " dirty" if git.get("dirty") else ""
        print(f"git {git.get('head')}{dirty}")


def _finite_numeric_summary(vals: pd.Series) -> dict[str, int | float | None]:
    finite = np.isfinite(vals)
    return {
        "finite": int(finite.sum()),
        "min": float(np.nanmin(vals)) if finite.any() else None,
        "max": float(np.nanmax(vals)) if finite.any() else None,
    }


def _integer_range_summary(vals: pd.Series) -> dict[str, int | None]:
    finite = np.isfinite(vals)
    return {
        "min": int(np.nanmin(vals)) if finite.any() else None,
        "max": int(np.nanmax(vals)) if finite.any() else None,
    }


def cmd_summarize(args: argparse.Namespace) -> None:
    df = _read_table_auto(args.results)
    summary: dict[str, object] = {
        "results": str(args.results),
        "row_count": int(len(df)),
        "columns": list(df.columns),
    }
    for col in ["test_mode", "calibration_status", "convergence_status"]:
        if col in df.columns:
            summary[f"{col}_counts"] = _value_counts(df[col])
    for col in ["empirical_p", "empirical_q", "p_val_calibrated", "fdr"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = _finite_numeric_summary(vals)
    for col in ["calibration_null_pool_size", "n_null_replicates"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = _integer_range_summary(vals)
    hash_cols = [
        col
        for col in [
            "settings_hash",
            "task_manifest_hash",
            "tree_hash",
            "trait_hash",
            "covariate_hash",
            "feature_matrix_hash",
        ]
        if col in df.columns
    ]
    summary["hash_columns"] = {
        col: sorted(str(x) for x in df[col].dropna().unique()) for col in hash_cols
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote summary: {out}")
