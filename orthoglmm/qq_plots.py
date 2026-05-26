#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import chi2, norm

_CHI2_MEDIAN_1DF = float(chi2.ppf(0.5, 1))  # ≈ 0.4549364
import pandas as pd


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
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    p = p[(p > 0) & (p <= 1)]
    if p.size == 0:
        return None
    chi2_vals = chi2.isf(p, 1)
    chi2_vals = chi2_vals[np.isfinite(chi2_vals)]
    if chi2_vals.size == 0:
        return None
    lam = float(np.median(chi2_vals) / _CHI2_MEDIAN_1DF)
    return lam


def _lambda_tail_from_p(pvals: np.ndarray, tail_fraction: float = 0.10) -> float | None:
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    p = p[(p > 0) & (p < 1)]
    if p.size == 0:
        return None
    tail_fraction = float(np.clip(tail_fraction, 0.0, 1.0))
    if tail_fraction <= 0 or tail_fraction >= 1:
        return None
    chi2_vals = chi2.isf(p, 1)
    chi2_vals = chi2_vals[np.isfinite(chi2_vals)]
    if chi2_vals.size == 0:
        return None
    quantile = 1.0 - tail_fraction
    return float(np.quantile(chi2_vals, quantile) / chi2.ppf(quantile, 1))


def _ks_d_from_p(pvals: np.ndarray) -> float | None:
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    p = np.sort(p[(p >= 0) & (p <= 1)])
    if p.size == 0:
        return None
    n = p.size
    d_plus = np.max(np.arange(1, n + 1) / n - p)
    d_minus = np.max(p - np.arange(0, n) / n)
    return float(max(d_plus, d_minus))


def _qc_suffix_from_p(pvals: np.ndarray) -> str:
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
    return "\n" + "; ".join(parts) if parts else ""


def _save_plot(x: np.ndarray, y: np.ndarray, title: str, outfile: Path) -> None:
    try:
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
    except Exception as e:
        # Fallback: save the data as CSV for plotting elsewhere
        outcsv = outfile.with_suffix(".csv")
        df = pd.DataFrame({"expected_neglog10p": x, "observed_neglog10p": y})
        df.to_csv(outcsv, index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate QQ plots from orthoglmm summaries")
    ap.add_argument("--summary_csv", default="summary_main_tests.csv", help="CSV from concat_results for main tests")
    ap.add_argument("--nodes_csv", default=None, help="Optional nodes CSV from concat_results for node tests")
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

    # Accept either legacy column names (test=gene_presence_enrichment/...) or
    # newer deterministic solver outputs that use test_mode=presence_absence/copy_number.
    test_col = None
    if "test" in df.columns:
        test_col = "test"
        test_map = {
            "gene_presence_enrichment": "presence",
            "gene_copynumber_enrichment": "copynumber",
        }
    elif "test_mode" in df.columns:
        test_col = "test_mode"
        test_map = {
            "presence_absence": "presence",
            "copy_number": "copynumber",
        }
    else:
        raise KeyError("summary_csv must have `test` or `test_mode` column")

    for label, test_key in [("presence", list(k for k, v in test_map.items() if v == "presence")),
                            ("copynumber", list(k for k, v in test_map.items() if v == "copynumber"))]:
        sub = df[df[test_col].isin(test_key)].copy()
        # Bayesian p
        if "bayes_p" in sub.columns and sub["bayes_p"].notna().any():
            p = sub["bayes_p"].astype(float).values
            x, y = _qq_data(p)
            ttl = f"QQ – {label} (Bayesian two-sided)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / f"qq_{label}_bayes.png")
        # Empirical p
        p_emp_cols = [c for c in ["p_empirical", "p_val_empirical"] if c in sub.columns]
        if p_emp_cols:
            p = sub[p_emp_cols[0]].astype(float).values
            x, y = _qq_data(p)
            ttl = f"QQ – {label} (empirical perm)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / f"qq_{label}_emp.png")
        # Calibrated isotonic p (if provided by pipeline/concat)
        p_iso_cols = [c for c in ["p_calibrated_iso", "p_val_calibrated"] if c in sub.columns]
        if p_iso_cols and sub[p_iso_cols[0]].notna().any():
            p = sub[p_iso_cols[0]].astype(float).values
            x, y = _qq_data(p)
            ttl = f"QQ – {label} (calibrated iso)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / f"qq_{label}_iso.png")

    # Node-level (optional)
    if args.nodes_csv and os.path.exists(args.nodes_csv):
        nd = pd.read_csv(args.nodes_csv)
        if "clade_bayes_p" in nd.columns and nd["clade_bayes_p"].notna().any():
            p = nd["clade_bayes_p"].astype(float).values
            x, y = _qq_data(p)
            ttl = "QQ – nodes (Bayesian two-sided)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / "qq_nodes_bayes.png")
        if "clade_p_empirical" in nd.columns and nd["clade_p_empirical"].notna().any():
            p = nd["clade_p_empirical"].astype(float).values
            x, y = _qq_data(p)
            ttl = "QQ – nodes (empirical perm)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / "qq_nodes_emp.png")
        if "clade_p_calibrated_iso" in nd.columns and nd["clade_p_calibrated_iso"].notna().any():
            p = nd["clade_p_calibrated_iso"].astype(float).values
            x, y = _qq_data(p)
            ttl = "QQ – nodes (calibrated iso)" + _qc_suffix_from_p(p)
            _save_plot(x, y, ttl, outdir / "qq_nodes_iso.png")

    # Optional: QQ on deterministic null suite (presence)
    if args.null_dir:
        import json
        from pathlib import Path as _P

        ndir = _P(args.null_dir)
        z_null: list[float] = []
        for jf in ndir.glob("NULL_*.json"):
            try:
                obj = json.loads(jf.read_text())
            except Exception:
                continue
            pres = obj.get("gene_presence_enrichment", {})
            z = pres.get("stat_z_beta")
            if z is not None:
                try:
                    z_null.append(float(z))
                except Exception:
                    continue
        if z_null:
            z_arr = np.asarray(z_null, dtype=float)
            # Raw p-values from z
            p_raw = 2.0 * (1.0 - norm.cdf(np.abs(z_arr)))
            x, y = _qq_data(p_raw)
            ttl = "QQ – null presence (raw)" + _qc_suffix_from_p(p_raw)
            _save_plot(x, y, ttl, outdir / "qq_null_presence_raw.png")

            # Calibrated p-values from calibrator, if provided
            if args.null_calibrator and os.path.exists(args.null_calibrator):
                try:
                    with open(args.null_calibrator, "r") as fh:
                        cal = json.load(fh)
                    pres_map = cal.get("presence") or {}
                    xs = pres_map.get("z") or []
                    ys = pres_map.get("p") or []
                    xs = [float(v) for v in xs]
                    ys = [float(v) for v in ys]

                    def _eval_iso(zv: float) -> float:
                        if not xs:
                            return float("nan")
                        p = ys[0]
                        for xi, yi in zip(xs, ys):
                            if zv >= xi:
                                p = yi
                            else:
                                break
                        return float(p)

                    p_iso = np.array([_eval_iso(z) for z in z_arr], dtype=float)
                    x2, y2 = _qq_data(p_iso)
                    ttl2 = "QQ – null presence (calibrated iso)" + _qc_suffix_from_p(p_iso)
                    _save_plot(x2, y2, ttl2, outdir / "qq_null_presence_iso.png")
                except Exception:
                    pass

    print("QQ outputs written to:")
    for fn in sorted(outdir.glob("qq_*.png")):
        print("  ", fn)


if __name__ == "__main__":
    main()
