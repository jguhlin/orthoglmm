#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import norm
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
    p = p[(p > 0) & (p < 1)]
    if p.size == 0:
        return None
    # Two-sided p to chi2 with 1 df via z = Phi^{-1}(1 - p/2)
    z = norm.isf(p / 2.0)
    chi2 = z * z
    lam = float(np.median(chi2) / 0.456)
    return lam


def _save_plot(x: np.ndarray, y: np.ndarray, title: str, outfile: Path) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore

        plt.figure(figsize=(5, 5))
        plt.plot(x, y, marker="o", linestyle="", markersize=3, alpha=0.7)
        lim = max(float(x.max()) if x.size else 0.0, float(y.max()) if y.size else 0.0, 1.0)
        plt.plot([0, lim], [0, lim], color="black", linewidth=1)
        plt.xlabel("Expected -log10(p)")
        plt.ylabel("Observed -log10(p)")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(outfile, dpi=160)
        plt.close()
    except Exception as e:
        # Fallback: save the data as CSV for plotting elsewhere
        outcsv = outfile.with_suffix(".csv")
        df = pd.DataFrame({"expected_neglog10p": x, "observed_neglog10p": y})
        df.to_csv(outcsv, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate QQ plots from orthoglmm summaries")
    ap.add_argument("--summary_csv", default="summary_main_tests.csv", help="CSV from concat_results for main tests")
    ap.add_argument("--nodes_csv", default=None, help="Optional nodes CSV from concat_results for node tests")
    ap.add_argument("--outdir", default=".", help="Output directory for QQ images")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.summary_csv)
    for label, test_key in [("presence", "gene_presence_enrichment"), ("copynumber", "gene_copynumber_enrichment")]:
        sub = df[df["test"] == test_key].copy()
        # Bayesian p
        if "bayes_p" in sub.columns and sub["bayes_p"].notna().any():
            p = sub["bayes_p"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = f"QQ – {label} (Bayesian two-sided)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / f"qq_{label}_bayes.png")
        # Empirical p
        if "p_empirical" in sub.columns and sub["p_empirical"].notna().any():
            p = sub["p_empirical"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = f"QQ – {label} (empirical perm)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / f"qq_{label}_emp.png")
        # Calibrated isotonic p (if provided by pipeline/concat)
        if "p_calibrated_iso" in sub.columns and sub["p_calibrated_iso"].notna().any():
            p = sub["p_calibrated_iso"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = f"QQ – {label} (calibrated iso)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / f"qq_{label}_iso.png")

    # Node-level (optional)
    if args.nodes_csv and os.path.exists(args.nodes_csv):
        nd = pd.read_csv(args.nodes_csv)
        if "clade_bayes_p" in nd.columns and nd["clade_bayes_p"].notna().any():
            p = nd["clade_bayes_p"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = "QQ – nodes (Bayesian two-sided)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / "qq_nodes_bayes.png")
        if "clade_p_empirical" in nd.columns and nd["clade_p_empirical"].notna().any():
            p = nd["clade_p_empirical"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = "QQ – nodes (empirical perm)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / "qq_nodes_emp.png")
        if "clade_p_calibrated_iso" in nd.columns and nd["clade_p_calibrated_iso"].notna().any():
            p = nd["clade_p_calibrated_iso"].astype(float).values
            x, y = _qq_data(p)
            lam = _lambda_gc_from_p(p)
            ttl = "QQ – nodes (calibrated iso)" + (f"; λGC={lam:.3f}" if lam is not None else "")
            _save_plot(x, y, ttl, outdir / "qq_nodes_iso.png")

    print("QQ outputs written to:")
    for fn in sorted(outdir.glob("qq_*.png")):
        print("  ", fn)


if __name__ == "__main__":
    main()
