"""Calibration and null-evaluation commands for the utility CLI."""

from __future__ import annotations

import argparse
import glob
import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from orthoglmm.statistics import mid_p_upper_array, uniform_ks, valid_p_mask


def _summarize_uniform_pvalues(
    name: str, arr: np.ndarray, bins: int, alpha: float
) -> dict:
    from scipy.stats import chisquare  # local import to keep base deps minimal

    x = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    x = x[valid_p_mask(x)]
    if x.size == 0:
        return {
            "name": name,
            "n": 0,
            "ks_D": np.nan,
            "ks_p": np.nan,
            "chi2": np.nan,
            "chi2_p": np.nan,
            "frac_le_0.01": np.nan,
            "frac_le_0.05": np.nan,
            "frac_le_0.10": np.nan,
            "q10": np.nan,
            "q50": np.nan,
            "q90": np.nan,
        }
    ks = uniform_ks(x)
    counts, _ = np.histogram(x, bins=np.linspace(0.0, 1.0, bins + 1))
    exp = np.full(bins, x.size / bins)
    chi2, chi2_p = chisquare(counts, f_exp=exp)
    return {
        "name": name,
        "n": int(x.size),
        "ks_D": float(ks["ks_d"]),
        "ks_p": float(ks["ks_p"]),
        "chi2": float(chi2),
        "chi2_p": float(chi2_p),
        "frac_le_0.01": float((x <= 0.01).mean()),
        "frac_le_0.05": float((x <= 0.05).mean()),
        "frac_le_0.10": float((x <= 0.10).mean()),
        "q10": float(np.quantile(x, 0.10)),
        "q50": float(np.quantile(x, 0.50)),
        "q90": float(np.quantile(x, 0.90)),
    }


def _evaluate_null_columns(df: pd.DataFrame, requested: Iterable[str]) -> list[str]:
    """Return requested p-value columns plus legacy isotonic columns if present."""

    cols = list(requested)
    for col in ("presence_iso", "copynumber_iso"):
        if col in df.columns and col not in cols:
            cols.append(col)
    return cols


def _format_uniform_summary(res: dict) -> str:
    return (
        f"- {res['name']}: n={res['n']}, KS D={res['ks_D']:.3f}, p={res['ks_p']:.3g}; "
        f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.3g}; "
        f"≤0.01={res['frac_le_0.01']:.3f}, ≤0.05={res['frac_le_0.05']:.3f}, "
        f"≤0.10={res['frac_le_0.10']:.3f}; "
        f"q10/50/90={res['q10']:.3f}/{res['q50']:.3f}/{res['q90']:.3f}"
    )


def _summarize_bayes_column(name: str, values: np.ndarray) -> dict[str, object]:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return {
        "name": name,
        "n": int(x.size),
        "frac_le_0.05": float((x <= 0.05).mean()) if x.size else float("nan"),
    }


def cmd_evaluate_null(args: argparse.Namespace) -> None:
    summary_path = Path(args.summary)
    if summary_path.is_dir():
        summary_path = summary_path / "null_suite_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)

    print("Calibration summary (Uniform(0,1) checks):")
    for col in _evaluate_null_columns(df, args.columns):
        if col not in df.columns:
            print(f"- {col}: [missing column]")
            continue
        res = _summarize_uniform_pvalues(
            col, df[col].dropna().to_numpy(), bins=args.bins, alpha=args.alpha
        )
        print(_format_uniform_summary(res))

    for bayes_col in ("presence_bayes", "copynumber_bayes"):
        if bayes_col in df.columns:
            res = _summarize_bayes_column(bayes_col, df[bayes_col].dropna().to_numpy())
            print(
                f"- {res['name']}: n={res['n']}, "
                f"frac ≤0.05 = {res['frac_le_0.05']:.3f}"
            )


def cmd_build_calibrator(args: argparse.Namespace) -> None:
    from orthoglmm.nulls import build_calibrator_from_null_dirs

    out = build_calibrator_from_null_dirs([Path(args.null_dir)])
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote calibrator to {args.out}")
    for k in ("presence", "copynumber"):
        if out.get(k):
            print(
                f"  {k}: {out['n_points'][k]} points, {len(out[k]['z'])} steps; "
                f"p@z=[{out[k]['p'][0]:.3f} @ {out[k]['z'][0]:.2f} ... "
                f"{out[k]['p'][-1]:.3e} @ {out[k]['z'][-1]:.2f}]"
            )
        else:
            print(f"  {k}: no data")


def _extract_node_canary_zbeta(path: Path) -> list[float]:
    """Extract finite node-canary z_beta values from one result JSON."""
    try:
        obj = json.loads(path.read_text())
    except Exception as exc:
        warnings.warn(f"{path}: failed to read JSON: {exc}", UserWarning)
        return []

    node_canary = obj.get("node_canary_null") or {}
    values = node_canary.get("zbeta")
    if values is None:
        warnings.warn(f"{path}: missing node_canary_null.zbeta", UserWarning)
        return []
    if not isinstance(values, (list, tuple)):
        warnings.warn(f"{path}: node_canary_null.zbeta is not a list", UserWarning)
        return []
    if not values:
        warnings.warn(f"{path}: empty node_canary_null.zbeta", UserWarning)
        return []

    out: list[float] = []
    for idx, value in enumerate(values):
        try:
            z = float(value)
        except (TypeError, ValueError):
            warnings.warn(
                f"{path}: non-numeric node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
            continue
        if np.isfinite(z):
            out.append(z)
        else:
            warnings.warn(
                f"{path}: non-finite node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
    return out


def _build_node_calibrator_payload(
    json_glob: str,
    *,
    created: str | None = None,
) -> dict[str, object]:
    """Build an isotonic node-calibrator payload from result JSON files."""
    from orthoglmm.nulls import isotonic_decreasing_fit

    zs: list[float] = []
    for path in sorted(glob.glob(json_glob)):
        zs.extend(_extract_node_canary_zbeta(Path(path)))
    if not zs:
        raise SystemExit(
            "No finite zbeta values found in node_canary_null across JSONs."
        )

    z_arr = np.asarray(zs, dtype=float)
    zs_sorted = np.sort(z_arr)
    pvals = mid_p_upper_array(zs_sorted, z_arr)
    zb, pb = isotonic_decreasing_fit(zs_sorted, pvals)
    if created is None:
        created = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    return {
        "stat": "z_beta",
        "tail": "upper",
        "source": json_glob,
        "created": created,
        "node": {"z": list(map(float, zb)), "p": list(map(float, pb))},
        "n_points": int(z_arr.size),
    }


def cmd_build_node_calibrator(args: argparse.Namespace) -> None:
    out = _build_node_calibrator_payload(args.json_glob)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        f"Wrote node calibrator to {args.out} "
        f"(n={out['n_points']}, steps={len(out['node']['z'])})"
    )
