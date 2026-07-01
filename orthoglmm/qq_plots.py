#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypeAlias

import numpy as np

import pandas as pd

from orthoglmm.statistics import (
    lambda_gc_from_p,
    lambda_tail_from_p,
    two_sided_p_from_z,
    uniform_ks,
)

CalibratorCurve: TypeAlias = tuple[list[float], list[float]]
_JSON_READ_ERRORS = (OSError, UnicodeDecodeError, json.JSONDecodeError)
_PLOT_WRITE_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
_NUMERIC_CONVERSION_ERRORS = (TypeError, ValueError, OverflowError)
_CALIBRATED_NULL_ERRORS = _JSON_READ_ERRORS + _NUMERIC_CONVERSION_ERRORS


@dataclass(frozen=True)
class PValuePlotSpec:
    columns: tuple[str, ...]
    title: str
    outfile: Path
    require_non_null: bool = True


def _qq_data(pvals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    p = p[(p > 0) & (p <= 1)]
    if p.size == 0:
        return np.array([]), np.array([])
    p_sorted = np.sort(p)
    m = p_sorted.size
    exp = (np.arange(1, m + 1) - 0.5) / m
    return -np.log10(exp), -np.log10(p_sorted)


def _lambda_gc_from_p(pvals: np.ndarray) -> float | None:
    return lambda_gc_from_p(pvals, empty=None)


def _lambda_tail_from_p(pvals: np.ndarray, tail_fraction: float = 0.10) -> float | None:
    return lambda_tail_from_p(pvals, tail_fraction, empty=None)


def _ks_d_from_p(pvals: np.ndarray) -> float | None:
    stats = uniform_ks(pvals)
    return None if int(stats["ks_n"]) == 0 else float(stats["ks_d"])


def _qc_suffix_from_p(pvals: np.ndarray) -> str:
    parts = _qc_suffix_parts(pvals)
    return "\n" + "; ".join(parts) if parts else ""


def _qc_suffix_parts(pvals: np.ndarray) -> list[str]:
    parts: list[str] = []
    lam = _lambda_gc_from_p(pvals)
    lam90 = _lambda_tail_from_p(pvals, 0.10)
    ks_d = _ks_d_from_p(pvals)
    if lam is not None:
        parts.append(f"lambdaGC={lam:.3f}")
    if lam90 is not None:
        parts.append(f"lambda90={lam90:.3f}")
    if ks_d is not None:
        parts.append(f"KS D={ks_d:.3f}")
    return parts


def _save_plot(x: np.ndarray, y: np.ndarray, title: str, outfile: Path) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_plot_image(x, y, title, outfile)
    except _PLOT_WRITE_ERRORS as e:
        _write_plot_fallback_csv(x, y, outfile, e)


def _write_plot_image(x: np.ndarray, y: np.ndarray, title: str, outfile: Path) -> None:
    import matplotlib.pyplot as plt  # type: ignore

    plt.figure(figsize=(6, 5.5))
    plt.plot(x, y, marker="o", linestyle="", markersize=3, alpha=0.7)
    lim = max(float(x.max()) if x.size else 0.0, float(y.max()) if y.size else 0.0, 1.0)
    plt.plot([0, lim], [0, lim], color="black", linewidth=1)
    plt.xlabel("Expected -log10(p)")
    plt.ylabel("Observed -log10(p)")
    plt.title(title)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(outfile, dpi=160)
    plt.close()


def _write_plot_fallback_csv(
    x: np.ndarray, y: np.ndarray, outfile: Path, exc: Exception
) -> None:
    outcsv = outfile.with_suffix(".csv")
    warnings.warn(
        f"Could not save QQ plot image {outfile}; wrote fallback CSV {outcsv}: {exc}",
        RuntimeWarning,
    )
    df = pd.DataFrame({"expected_neglog10p": x, "observed_neglog10p": y})
    df.to_csv(outcsv, index=False)


def _summary_test_mapping(df: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Return the test column and canonical mode mapping for a summary table."""

    if "test" in df.columns:
        return "test", {
            "gene_presence_enrichment": "presence",
            "gene_copynumber_enrichment": "copynumber",
        }
    if "test_mode" in df.columns:
        mapping = {
            "presence_absence": "presence",
            "copy_number": "copynumber",
        }
        for mode in sorted(df["test_mode"].dropna().astype(str).unique()):
            mapping.setdefault(mode, _mode_label(mode))
        return "test_mode", mapping
    raise KeyError("summary_csv must have `test` or `test_mode` column")


def _mode_label(mode: str) -> str:
    """Return a stable, filename-safe label for a solver test mode."""

    aliases = {
        "presence_absence": "presence",
        "copy_number": "copynumber",
    }
    mode = str(mode)
    if mode in aliases:
        return aliases[mode]
    label = re.sub(r"[^A-Za-z0-9]+", "_", mode.strip().lower()).strip("_")
    return label or "mode"


def _summary_mode_groups(test_map: dict[str, str]) -> list[tuple[str, list[str]]]:
    """Return canonical QQ groups in deterministic order."""

    grouped: dict[str, list[str]] = {}
    for key, label in test_map.items():
        grouped.setdefault(str(label), []).append(str(key))
    preferred = ["presence", "copynumber"]
    labels = [label for label in preferred if label in grouped]
    labels.extend(sorted(label for label in grouped if label not in set(preferred)))
    return [(label, sorted(grouped[label])) for label in labels]


def _first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def _plot_pvalue_column(
    df: pd.DataFrame,
    *,
    spec: PValuePlotSpec,
) -> None:
    column = _first_existing_column(df, list(spec.columns))
    if column is None:
        return
    if spec.require_non_null and not df[column].notna().any():
        return
    p = df[column].astype(float).values
    x, y = _qq_data(p)
    _save_plot(x, y, spec.title + _qc_suffix_from_p(p), spec.outfile)


def _plot_summary_qq(df: pd.DataFrame, outdir: Path) -> None:
    test_col, test_map = _summary_test_mapping(df)
    for label, test_key in _summary_mode_groups(test_map):
        sub = df[df[test_col].isin(test_key)].copy()
        for spec in _summary_plot_specs(label, outdir):
            _plot_pvalue_column(sub, spec=spec)


def _summary_plot_specs(label: str, outdir: Path) -> tuple[PValuePlotSpec, ...]:
    return (
        PValuePlotSpec(
            columns=("bayes_p",),
            title=f"QQ – {label} (Bayesian two-sided)",
            outfile=outdir / f"qq_{label}_bayes.png",
        ),
        PValuePlotSpec(
            columns=("p_empirical", "p_val_empirical"),
            title=f"QQ – {label} (empirical perm)",
            outfile=outdir / f"qq_{label}_emp.png",
            require_non_null=False,
        ),
        PValuePlotSpec(
            columns=("p_calibrated_iso", "p_val_calibrated"),
            title=f"QQ – {label} (calibrated iso)",
            outfile=outdir / f"qq_{label}_iso.png",
        ),
    )


def _plot_node_qq(nodes_csv: str | None, outdir: Path) -> None:
    if not nodes_csv or not os.path.exists(nodes_csv):
        return
    nd = pd.read_csv(nodes_csv)
    for spec in _node_plot_specs(outdir):
        _plot_pvalue_column(nd, spec=spec)


def _node_plot_specs(outdir: Path) -> tuple[PValuePlotSpec, ...]:
    return (
        PValuePlotSpec(
            columns=("clade_bayes_p",),
            title="QQ – nodes (Bayesian two-sided)",
            outfile=outdir / "qq_nodes_bayes.png",
        ),
        PValuePlotSpec(
            columns=("clade_p_empirical",),
            title="QQ – nodes (empirical perm)",
            outfile=outdir / "qq_nodes_emp.png",
        ),
        PValuePlotSpec(
            columns=("clade_p_calibrated_iso",),
            title="QQ – nodes (calibrated iso)",
            outfile=outdir / "qq_nodes_iso.png",
        ),
    )


def _load_null_z_scores(null_dir: str | Path) -> list[float]:
    ndir = Path(null_dir)
    z_null: list[float] = []
    for jf in ndir.glob("NULL_*.json"):
        obj = _read_null_json(jf)
        if obj is None:
            continue
        z = _presence_null_z_score(obj, jf)
        if z is not None:
            z_null.append(z)
    return z_null


def _read_null_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except _JSON_READ_ERRORS as exc:
        warnings.warn(
            f"Skipping unreadable null JSON {path}: {exc}",
            RuntimeWarning,
        )
        return None


def _presence_null_z_score(obj: dict, path: Path) -> float | None:
    z = obj.get("gene_presence_enrichment", {}).get("stat_z_beta")
    if z is None:
        return None
    try:
        return float(z)
    except _NUMERIC_CONVERSION_ERRORS as exc:
        warnings.warn(
            f"Skipping non-numeric null z-score in {path}: {z!r} ({exc})",
            RuntimeWarning,
        )
        return None


def _eval_stepwise_iso(zv: float, xs: list[float], ys: list[float]) -> float:
    if not xs:
        return float("nan")
    p = ys[0]
    for xi, yi in zip(xs, ys):
        if zv >= xi:
            p = yi
        else:
            break
    return float(p)


def _load_presence_calibrator(path: str | Path) -> CalibratorCurve:
    return _load_presence_calibrator_cached(str(Path(path)))


@lru_cache(maxsize=16)
def _load_presence_calibrator_cached(path: str) -> CalibratorCurve:
    with Path(path).open("r", encoding="utf-8") as fh:
        cal = json.load(fh)
    pres_map = cal.get("presence") or {}
    xs = [float(v) for v in (pres_map.get("z") or [])]
    ys = [float(v) for v in (pres_map.get("p") or [])]
    return xs, ys


def _plot_null_suite(
    null_dir: str | None, null_calibrator: str | None, outdir: Path
) -> None:
    if not null_dir:
        return
    z_null = _load_null_z_scores(null_dir)
    if not z_null:
        return

    z_arr = np.asarray(z_null, dtype=float)
    _plot_raw_null_presence(z_arr, outdir)

    if null_calibrator and os.path.exists(null_calibrator):
        _plot_calibrated_null_presence_from_path(z_arr, null_calibrator, outdir)


def _plot_raw_null_presence(z_arr: np.ndarray, outdir: Path) -> None:
    p_raw = two_sided_p_from_z(z_arr)
    x, y = _qq_data(p_raw)
    ttl = "QQ – null presence (raw)" + _qc_suffix_from_p(p_raw)
    _save_plot(x, y, ttl, outdir / "qq_null_presence_raw.png")


def _plot_calibrated_null_presence(
    z_arr: np.ndarray, calibrator: CalibratorCurve, outdir: Path
) -> None:
    p_iso = _calibrated_null_presence_pvalues_from_curve(z_arr, calibrator)
    x, y = _qq_data(p_iso)
    ttl = "QQ – null presence (calibrated iso)" + _qc_suffix_from_p(p_iso)
    _save_plot(x, y, ttl, outdir / "qq_null_presence_iso.png")


def _plot_calibrated_null_presence_from_path(
    z_arr: np.ndarray, null_calibrator: str | Path, outdir: Path
) -> None:
    try:
        calibrator = _load_presence_calibrator(null_calibrator)
        _plot_calibrated_null_presence(z_arr, calibrator, outdir)
    except _CALIBRATED_NULL_ERRORS as exc:
        warnings.warn(
            f"Could not generate calibrated null QQ plot: {exc}",
            RuntimeWarning,
        )


def _calibrated_null_presence_pvalues(
    z_arr: np.ndarray, null_calibrator: str | Path
) -> np.ndarray:
    return _calibrated_null_presence_pvalues_from_curve(
        z_arr, _load_presence_calibrator(null_calibrator)
    )


def _calibrated_null_presence_pvalues_from_curve(
    z_arr: np.ndarray, calibrator: CalibratorCurve
) -> np.ndarray:
    xs, ys = calibrator
    return np.array([_eval_stepwise_iso(z, xs, ys) for z in z_arr], dtype=float)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Generate QQ plots from orthoglmm summaries"
    )
    ap.add_argument(
        "--summary_csv",
        default="summary_main_tests.csv",
        help="CSV from concat_results for main tests",
    )
    ap.add_argument(
        "--nodes_csv",
        default=None,
        help="Optional nodes CSV from concat_results for node tests",
    )
    ap.add_argument("--outdir", default=".", help="Output directory for QQ images")
    ap.add_argument(
        "--null-dir",
        default=None,
        help="Optional directory with NULL_*.json (deterministic null suite) to plot null QQ curves.",
    )
    ap.add_argument(
        "--null-calibrator",
        default=None,
        help="Optional calibrator_zbeta.json; when provided, also plot QQ for calibrated null p-values.",
    )
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.summary_csv)

    _plot_summary_qq(df, outdir)

    # Node-level (optional)
    _plot_node_qq(args.nodes_csv, outdir)

    # Optional: QQ on deterministic null suite (presence)
    _plot_null_suite(args.null_dir, args.null_calibrator, outdir)

    print("QQ outputs written to:")
    for fn in sorted(outdir.glob("qq_*.png")):
        print("  ", fn)


if __name__ == "__main__":
    main()
