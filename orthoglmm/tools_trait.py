"""Trait-diagnostic and residualization command helpers for orthoglmm.tools."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def _trait_evolution_command(
    args: argparse.Namespace, *, rscript: str, script_path: Path
) -> list[str]:
    cmd = [
        rscript,
        str(script_path),
        "--tree",
        args.tree,
        "--phenotype-csv",
        args.phenotype_csv,
        "--species-column",
        args.species_column,
        "--trait-column",
        args.trait_column,
        "--out-csv",
        args.out_csv,
    ]
    if args.out_json:
        cmd.extend(["--out-json", args.out_json])
    return cmd


def cmd_trait_evolution(args: argparse.Namespace) -> None:
    rscript = args.rscript or shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Rscript not found in PATH; install R or pass --rscript.")

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "trait_evolution_diagnostics.R"
    if not script_path.exists():
        raise SystemExit(f"Missing script: {script_path}")

    cmd = _trait_evolution_command(args, rscript=rscript, script_path=script_path)
    subprocess.run(cmd, check=True)


def _log10_safe(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return np.log10(arr)


def _prepare_residualization_inputs(
    df: pd.DataFrame,
    *,
    trait_column: str,
    covariate_columns: list[str],
    log10_trait: bool,
    log10_covariates: bool,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols = [trait_column] + list(covariate_columns)
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Missing columns: {missing_cols}")

    sub = df[cols].copy()
    sub = sub.apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    sub = sub[mask]
    if sub.empty:
        raise SystemExit("No rows left after dropping missing values.")

    y = sub[trait_column].to_numpy(dtype=float)
    X = sub[list(covariate_columns)].to_numpy(dtype=float)

    if log10_trait:
        if np.any(y <= 0):
            raise SystemExit("Trait has non-positive values; cannot log10.")
        y = _log10_safe(y)
    if log10_covariates:
        if np.any(X <= 0):
            raise SystemExit("Covariates have non-positive values; cannot log10.")
        X = _log10_safe(X)
    return sub, y, X


def _residualize_vectors(y: np.ndarray, X: np.ndarray, method: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if method == "sma":
        if X.shape[1] != 1:
            raise SystemExit("SMA requires exactly one covariate.")
        x = X[:, 0]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        sx = float(np.std(x, ddof=1))
        sy = float(np.std(y, ddof=1))
        if sx == 0 or sy == 0:
            raise SystemExit("Cannot compute SMA with zero variance.")
        r = float(np.corrcoef(x, y)[0, 1])
        slope = float(np.sign(r) * (sy / sx))
        intercept = float(y_mean - slope * x_mean)
        y_hat = intercept + slope * x
    else:
        X_design = np.column_stack([np.ones(len(y)), X])
        coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        y_hat = X_design @ coef
    return y - y_hat


def cmd_residualize_trait(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input_csv)
    sub, y, X = _prepare_residualization_inputs(
        df,
        trait_column=args.trait_column,
        covariate_columns=list(args.covariate_columns),
        log10_trait=args.log10_trait,
        log10_covariates=args.log10_covariates,
    )
    resid = _residualize_vectors(y, X, args.method)
    out_col = args.out_column or f"{args.trait_column}_resid"
    df[out_col] = np.nan
    df.loc[sub.index, out_col] = resid
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote residualized trait to {args.out_csv} (column: {out_col})")
