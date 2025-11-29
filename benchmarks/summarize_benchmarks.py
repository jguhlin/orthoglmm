#!/usr/bin/env python3
"""Aggregate benchmark outputs into comparison summary tables.

This script is invoked by ``run_benchmark.bash`` after all frameworks have
finished.  It collects the canonical simulation outputs (phyloglm, phylolm,
brms, MCMCglmm, OrthoGLMM), computes accuracy/power metrics, and writes the
``benchmark_comparison_summary*.csv`` files.  Any stale chunk artifacts are
ignored because we explicitly point to the fresh Laplace outputs produced in
the current run.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

METHOD_ORDER = {
    "MCMCglmm": 0,
    "OrthoGLMM-Laplace": 1,
    "brms": 2,
    "phylolm": 3,
    "phyloglm": 4,
}


def _normal_two_sided(beta: float, se: float) -> float:
    if not (math.isfinite(beta) and math.isfinite(se)) or se <= 0:
        return float("nan")
    z = beta / se
    return math.erfc(abs(z) / math.sqrt(2.0))


def _sort_chunks(paths: Iterable[Path]) -> List[Path]:
    def key(path: Path) -> Tuple[int, int]:
        m = re.search(r"chunk_(\d+)_(\d+)", path.name)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        return (0, 0)

    return sorted(paths, key=key)


def _concat_chunks(results_dir: Path, pattern: str, output_name: str) -> Optional[pd.DataFrame]:
    files = _sort_chunks(results_dir.glob(pattern))
    if not files:
        return None
    frames = [pd.read_csv(path) for path in files]
    df = pd.concat(frames, ignore_index=True)
    out_path = results_dir / output_name
    df.to_csv(out_path, index=False)
    return df


def _filter_ok(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "status" in out.columns:
        mask = out["status"].fillna("").str.lower() == "ok"
        out = out[mask]
    if "fit_status" in out.columns:
        fit_mask = out["fit_status"].fillna("ok").str.lower() == "ok"
        out = out[fit_mask]
    return out


def _summarize(
    method: str,
    mode: str,
    df: pd.DataFrame,
    true_beta: float,
    expected: Optional[int] = None,
) -> Dict[str, float]:
    valid = df[np.isfinite(df["beta"])]
    n = len(valid)
    if n == 0:
        raise ValueError(f"No valid rows for {method} {mode}")
    if expected is not None and n != expected:
        print(
            f"[WARN] {method} {mode}: expected {expected} rows but found {n}; summarizing available rows",
            file=sys.stderr,
        )

    mean_beta = float(valid["beta"].mean())
    median_beta = float(valid["beta"].median())
    bias = mean_beta - true_beta
    rmse = float(np.sqrt(((valid["beta"] - true_beta) ** 2).mean()))

    se_series = valid.get("se")
    if se_series is not None and se_series.notna().any():
        median_se = float(se_series.median(skipna=True))
    else:
        median_se = float("nan")

    p_series = valid.get("p_value")
    if p_series is not None and p_series.notna().any():
        median_p = float(p_series.median(skipna=True))
        mask = p_series.notna()
        power = float((p_series[mask] < 0.05).mean()) if mask.any() else float("nan")
    else:
        median_p = float("nan")
        power = float("nan")

    if se_series is not None:
        mask = se_series.notna() & valid["beta"].notna()
        if mask.any():
            lower = valid.loc[mask, "beta"] - 1.96 * se_series[mask]
            upper = valid.loc[mask, "beta"] + 1.96 * se_series[mask]
            coverage = float(((lower <= true_beta) & (upper >= true_beta)).mean())
        else:
            coverage = float("nan")
    else:
        coverage = float("nan")

    if "runtime_sec" in valid.columns:
        runtime_col = valid["runtime_sec"]
        runtime = float(runtime_col.mean()) if runtime_col.notna().any() else float("nan")
    else:
        runtime = float("nan")

    return {
        "method": method,
        "mode": mode,
        "n": n,
        "mean_beta": mean_beta,
        "median_beta": median_beta,
        "bias": float(bias),
        "rmse": rmse,
        "median_se": median_se,
        "median_p": median_p,
        "power_0.05": power,
        "coverage_95": coverage,
        "mean_runtime_sec": runtime,
    }


def load_datasets(results_dir: Path) -> Dict[Tuple[str, str], pd.DataFrame]:
    datasets: Dict[Tuple[str, str], pd.DataFrame] = {}

    ortho_presence = results_dir / "sim_benchmark_orthoglmm_presence.csv"
    if ortho_presence.exists():
        df = pd.read_csv(ortho_presence).copy()
        df.rename(
            columns={"beta_mean": "beta", "beta_sd": "se", "p_two_sided": "p_value"}, inplace=True
        )
        df["mode"] = "presence"
        datasets[("OrthoGLMM-Laplace", "presence")] = df

    ortho_copy = results_dir / "sim_benchmark_orthoglmm_copy.csv"
    if ortho_copy.exists():
        df = pd.read_csv(ortho_copy).copy()
        df.rename(
            columns={"beta_mean": "beta", "beta_sd": "se", "p_two_sided": "p_value"}, inplace=True
        )
        df["mode"] = "copy"
        datasets[("OrthoGLMM-Laplace", "copy")] = df

    for mode in ("presence", "copy"):
        chunks = _concat_chunks(results_dir, f"sim_brms_{mode}_chunk_*_*.csv", f"sim_brms_{mode}_all.csv")
        if chunks is not None:
            df = _filter_ok(chunks)
            if not df.empty:
                df = df.copy()
                df["se"] = df["se"].astype(float)
                df["beta"] = df["beta"].astype(float)
                df["p_value"] = df.apply(lambda row: _normal_two_sided(row["beta"], row["se"]), axis=1)
                datasets[("brms", mode)] = df

    for mode in ("presence", "copy"):
        chunks = _concat_chunks(
            results_dir, f"sim_mcmcglmm_{mode}_chunk_*_*.csv", f"sim_mcmcglmm_{mode}_all.csv"
        )
        if chunks is not None:
            df = _filter_ok(chunks)
            if not df.empty:
                df = df.copy()
                df.rename(columns={"pMCMC": "p_value"}, inplace=True)
                datasets[("MCMCglmm", mode)] = df

    phyloglm = results_dir / "sim_benchmark.csv_phyloglm_presence.csv"
    if phyloglm.exists():
        df = _filter_ok(pd.read_csv(phyloglm))
        if not df.empty:
            datasets[("phyloglm", "presence")] = df

    phylolm = results_dir / "sim_benchmark.csv_phylolm_copy.csv"
    if phylolm.exists():
        df = _filter_ok(pd.read_csv(phylolm))
        if not df.empty:
            datasets[("phylolm", "copy")] = df

    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark outputs")
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--meta-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-latest", type=Path, required=True)
    args = parser.parse_args()

    results_dir = args.results_dir
    datasets = load_datasets(results_dir)
    if not datasets:
        raise SystemExit("No benchmark datasets found. Did the pipeline run?")

    meta = json.loads(Path(args.meta_json).read_text())
    true_beta = float(meta.get("effect_size", 0.0))
    expected = int(meta.get("n_replicates", 0)) or None

    summaries = []
    for (method, mode), df in datasets.items():
        method_expected = expected
        if method in {"phyloglm", "phylolm"}:
            method_expected = None
        summary = _summarize(method, mode, df, true_beta, expected=method_expected)
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df["_method_rank"] = summary_df["method"].map(METHOD_ORDER).fillna(999)
    summary_df.sort_values(["mode", "_method_rank", "method"], inplace=True)
    summary_df.drop(columns="_method_rank", inplace=True)
    summary_df.to_csv(args.output_csv, index=False)
    summary_df.to_csv(args.output_latest, index=False)
    print(f"Wrote {len(summary_df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
METHOD_ORDER = {
    "MCMCglmm": 0,
    "OrthoGLMM-Laplace": 1,
    "brms": 2,
    "phylolm": 3,
    "phyloglm": 4,
}
