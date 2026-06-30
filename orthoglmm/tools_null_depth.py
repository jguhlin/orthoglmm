"""Null-depth projection command helpers for orthoglmm.tools."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from orthoglmm.statistics import (
    empirical_p_floor,
    projected_empirical_q_floor,
    required_null_pool_size_for_q_floor,
)


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.fillna("NA").value_counts().items()}


def _read_table_auto(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def _expand_table_inputs(inputs: Iterable[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        text = str(item)
        matches = sorted(Path(p) for p in glob.glob(text))
        paths.extend(matches if matches else [Path(text)])
    return paths


def _safe_numeric(values) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors="coerce")


def _null_depth_perms(pool_size: int, reps: int) -> int:
    return int(np.ceil(pool_size / reps)) if pool_size >= 0 else -1


def _null_depth_projection_fields(
    current_q: float,
    current_n: int,
    target_q: float,
    reps: int,
    safety_margin: float,
) -> dict[str, object]:
    required_n = required_null_pool_size_for_q_floor(current_q, current_n, target_q)
    recommended_n = (
        int(np.ceil(required_n * (1.0 + safety_margin))) if required_n >= 0 else -1
    )
    additional_n = max(0, required_n - current_n) if required_n >= 0 else -1
    recommended_additional_n = (
        max(0, recommended_n - current_n) if recommended_n >= 0 else -1
    )
    return {
        "target_q_floor": target_q,
        "required_null_pool_size": required_n,
        "required_reps_per_bin": reps,
        "required_perms_at_reps_per_bin": _null_depth_perms(required_n, reps),
        "safety_margin": safety_margin,
        "recommended_null_pool_size": recommended_n,
        "recommended_perms_at_reps_per_bin": _null_depth_perms(recommended_n, reps),
        "current_meets_target": bool(current_q <= target_q),
        "additional_null_pool_size": additional_n,
        "additional_perms_at_reps_per_bin": _null_depth_perms(additional_n, reps),
        "recommended_additional_null_pool_size": recommended_additional_n,
        "recommended_additional_perms_at_reps_per_bin": _null_depth_perms(
            recommended_additional_n, reps
        ),
        "projected_q_floor_at_required": (
            projected_empirical_q_floor(current_q, current_n, required_n)
            if required_n >= 0
            else np.nan
        ),
    }


def _null_depth_manual_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    current_q = float(args.current_q_floor)
    current_n = int(args.current_null_pool_size)
    reps = max(1, int(args.reps_per_bin))
    safety_margin = float(args.safety_margin)
    rows: list[dict[str, object]] = []
    for target_q in args.target_q:
        rows.append(
            {
                "source": "manual",
                "test_mode": args.test_mode or "NA",
                "calibration_bin": args.calibration_bin or "NA",
                "row_count": 0,
                "current_min_empirical_q": current_q,
                "current_min_empirical_p": np.nan,
                "current_null_pool_size": current_n,
                "current_empirical_p_floor": empirical_p_floor(current_n),
                **_null_depth_projection_fields(
                    current_q,
                    current_n,
                    float(target_q),
                    reps,
                    safety_margin,
                ),
            }
        )
    return rows


def _null_depth_table_rows(
    source: Path,
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    q_col = args.q_col
    p_col = args.p_col
    pool_col = args.pool_col
    missing = [col for col in [q_col, pool_col] if col not in df.columns]
    if missing:
        raise SystemExit(f"{source}: missing required columns: {', '.join(missing)}")

    group_cols = [
        col
        for col in [args.test_col, args.bin_col, pool_col]
        if col and col in df.columns
    ]
    if not group_cols:
        group_cols = [pool_col]

    reps = max(1, int(args.reps_per_bin))
    safety_margin = float(args.safety_margin)
    q_values = _safe_numeric(df[q_col])
    p_values = _safe_numeric(df[p_col]) if p_col in df.columns else None
    pools = _safe_numeric(df[pool_col])
    work = df.copy()
    work["__q"] = q_values
    work["__pool"] = pools
    if p_values is not None:
        work["__p"] = p_values
    work = work[np.isfinite(work["__q"]) & np.isfinite(work["__pool"])]
    work = work[(work["__q"] >= 0.0) & (work["__q"] <= 1.0) & (work["__pool"] >= 0)]
    if work.empty:
        return []

    rows: list[dict[str, object]] = []
    grouped = work.groupby(group_cols, dropna=False, sort=True)
    for key, sub in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        key_map = dict(zip(group_cols, key_tuple))
        current_q = float(sub["__q"].min())
        pool_size = int(np.nanmax(sub["__pool"]))
        min_p = float(sub["__p"].min()) if "__p" in sub.columns else np.nan
        base = {
            "source": str(source),
            "test_mode": str(key_map.get(args.test_col, "NA")),
            "calibration_bin": str(key_map.get(args.bin_col, "NA")),
            "row_count": int(len(sub)),
            "current_min_empirical_q": current_q,
            "current_min_empirical_p": min_p,
            "current_null_pool_size": pool_size,
            "current_empirical_p_floor": empirical_p_floor(pool_size),
        }
        for target_q in args.target_q:
            rows.append(
                {
                    **base,
                    **_null_depth_projection_fields(
                        current_q,
                        pool_size,
                        float(target_q),
                        reps,
                        safety_margin,
                    ),
                }
            )
    return rows


def cmd_predict_null_depth(args: argparse.Namespace) -> None:
    if float(args.safety_margin) < 0.0:
        raise SystemExit("--safety-margin must be non-negative")
    if int(args.reps_per_bin) <= 0:
        raise SystemExit("--reps-per-bin must be positive")
    if any(float(target) <= 0.0 or float(target) > 1.0 for target in args.target_q):
        raise SystemExit("--target-q values must be in (0, 1]")

    rows: list[dict[str, object]] = []
    if args.results:
        for path in _expand_table_inputs(args.results):
            if not path.exists():
                raise SystemExit(f"Results table not found: {path}")
            rows.extend(_null_depth_table_rows(path, _read_table_auto(path), args))
    else:
        if args.current_q_floor is None or args.current_null_pool_size is None:
            raise SystemExit(
                "Provide --results, or provide both --current-q-floor and "
                "--current-null-pool-size for manual projection."
            )
        rows.extend(_null_depth_manual_rows(args))

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise SystemExit("No finite empirical q/null-pool rows were available")
    sort_cols = [
        col
        for col in ["source", "test_mode", "calibration_bin", "target_q_floor"]
        if col in out_df.columns
    ]
    out_df = out_df.sort_values(sort_cols).reset_index(drop=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".parquet":
            out_df.to_parquet(out, index=False)
        else:
            out_df.to_csv(out, index=False)
        print(f"Wrote null-depth projection: {out}")
    else:
        print(out_df.to_csv(index=False), end="")
