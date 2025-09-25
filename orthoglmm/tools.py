"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple, List, Dict

import numpy as np
import pandas as pd


# ------------------------------ evaluate-null ------------------------------

def _summarize_uniform_pvalues(name: str, arr: np.ndarray, bins: int, alpha: float) -> dict:
    from scipy.stats import kstest, chisquare  # local import to keep base deps minimal

    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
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
    eps = 1e-12
    x = np.clip(x, eps, 1.0 - eps)
    D, ks_p = kstest(x, "uniform")
    counts, _ = np.histogram(x, bins=np.linspace(0.0, 1.0, bins + 1))
    exp = np.full(bins, x.size / bins)
    chi2, chi2_p = chisquare(counts, f_exp=exp)
    return {
        "name": name,
        "n": int(x.size),
        "ks_D": float(D),
        "ks_p": float(ks_p),
        "chi2": float(chi2),
        "chi2_p": float(chi2_p),
        "frac_le_0.01": float((x <= 0.01).mean()),
        "frac_le_0.05": float((x <= 0.05).mean()),
        "frac_le_0.10": float((x <= 0.10).mean()),
        "q10": float(np.quantile(x, 0.10)),
        "q50": float(np.quantile(x, 0.50)),
        "q90": float(np.quantile(x, 0.90)),
    }


def cmd_evaluate_null(args: argparse.Namespace) -> None:
    summary_path = Path(args.summary)
    if summary_path.is_dir():
        summary_path = summary_path / "null_suite_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)
    extra_cols = []
    for c in ("presence_iso", "copynumber_iso"):
        if c in df.columns and c not in args.columns:
            extra_cols.append(c)

    print("Calibration summary (Uniform(0,1) checks):")
    for col in list(args.columns) + extra_cols:
        if col not in df.columns:
            print(f"- {col}: [missing column]")
            continue
        res = _summarize_uniform_pvalues(col, df[col].dropna().to_numpy(), bins=args.bins, alpha=args.alpha)
        print(
            f"- {res['name']}: n={res['n']}, KS D={res['ks_D']:.3f}, p={res['ks_p']:.3g}; "
            f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.3g}; "
            f"≤0.01={res['frac_le_0.01']:.3f}, ≤0.05={res['frac_le_0.05']:.3f}, ≤0.10={res['frac_le_0.10']:.3f}; "
            f"q10/50/90={res['q10']:.3f}/{res['q50']:.3f}/{res['q90']:.3f}"
        )

    for bayes_col in ("presence_bayes", "copynumber_bayes"):
        if bayes_col in df.columns:
            x = df[bayes_col].dropna().to_numpy()
            frac05 = float((x <= 0.05).mean()) if x.size else float("nan")
            print(f"- {bayes_col}: n={x.size}, frac ≤0.05 = {frac05:.3f}")


# ----------------------------- build-calibrator -----------------------------

def mid_p_upper(obs: float, vals: Iterable[float]) -> float:
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if not np.isfinite(obs) or arr.size == 0:
        return float("nan")
    gt = int(np.sum(arr > obs))
    eq = int(np.sum(arr == obs))
    return (1.0 + gt + 0.5 * eq) / (1.0 + arr.size)


def isotonic_decreasing_fit(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    v = -y.copy()
    w = np.ones_like(v)
    means: List[float] = []
    weights: List[float] = []
    for i in range(v.size):
        means.append(float(v[i]))
        weights.append(float(w[i]))
        while len(means) >= 2 and means[-2] > means[-1] + 1e-18:
            m2, m1 = means[-2], means[-1]
            w2, w1 = weights[-2], weights[-1]
            new_w = w1 + w2
            new_m = (w1 * m1 + w2 * m2) / new_w
            means[-2:] = [new_m]
            weights[-2:] = [new_w]
    y_fit = np.empty_like(y)
    idx = 0
    for m, ww in zip(means, weights):
        k = int(round(ww))
        y_fit[idx: idx + k] = -m
        idx += k
    xb: List[float] = []
    pb: List[float] = []
    last = None
    for xi, yi in zip(x, y_fit):
        if last is None or abs(yi - last) > 1e-15:
            xb.append(float(xi))
            pb.append(float(yi))
            last = float(yi)
    return np.array(xb, dtype=float), np.array(pb, dtype=float)


def collect_pairs(null_dir: Path) -> Dict[str, List[Tuple[float, float]]]:
    pairs = {"presence": [], "copynumber": []}
    for jf in sorted(Path(null_dir).glob("NULL_*.json")):
        try:
            obj = json.loads(jf.read_text())
        except Exception:
            continue
        pres = obj.get("gene_presence_enrichment", {})
        can = obj.get("canary_null", {})
        z_obs = pres.get("stat_z_beta")
        pool = [d.get("stat_z_beta") for d in (can.get("presence") or []) if isinstance(d, dict) and (d.get("stat_z_beta") is not None)]
        if z_obs is not None and pool:
            p = mid_p_upper(float(z_obs), pool)
            if np.isfinite(p):
                pairs["presence"].append((float(z_obs), float(p)))
        cop = obj.get("gene_copynumber_enrichment", {})
        zc = cop.get("stat_z_beta")
        poolc = [d.get("stat_z_beta") for d in (can.get("copynumber") or []) if isinstance(d, dict) and (d.get("stat_z_beta") is not None)]
        if zc is not None and poolc:
            pc = mid_p_upper(float(zc), poolc)
            if np.isfinite(pc):
                pairs["copynumber"].append((float(zc), float(pc)))
    return pairs


def cmd_build_calibrator(args: argparse.Namespace) -> None:
    pairs = collect_pairs(Path(args.null_dir))
    out = {
        "stat": "z_beta",
        "tail": "upper",
        "source": str(args.null_dir),
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "presence": None,
        "copynumber": None,
        "n_points": {k: len(v) for k, v in pairs.items()},
    }
    for key in ("presence", "copynumber"):
        if not pairs[key]:
            continue
        z, p = zip(*pairs[key])
        zb, pb = isotonic_decreasing_fit(np.array(z, float), np.array(p, float))
        out[key] = {"z": list(map(float, zb)), "p": list(map(float, pb))}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote calibrator to {args.out}")
    for k in ("presence", "copynumber"):
        if out.get(k):
            print(f"  {k}: {out['n_points'][k]} points, {len(out[k]['z'])} steps; p@z=[{out[k]['p'][0]:.3f} @ {out[k]['z'][0]:.2f} ... {out[k]['p'][-1]:.3e} @ {out[k]['z'][-1]:.2f}]")
        else:
            print(f"  {k}: no data")


# ------------------------------- summarize-og -------------------------------

def cmd_summarize_og(args: argparse.Namespace) -> None:
    try:
        import summarize_result as _sr
    except Exception as e:
        raise SystemExit(f"Could not import summarize_result.py from repo root: {e}")
    try:
        obj = json.loads(Path(args.json_file).read_text())
    except Exception as e:
        raise SystemExit(f"Failed to read JSON: {e}")
    txt = _sr.summarize(obj, alpha=args.alpha, emp_alpha=args.emp_alpha, markdown=args.markdown, metrics_csv=args.metrics_csv)
    print(txt)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="orthoglmm.tools: consolidated utilities")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("evaluate-null", help="Evaluate uniformity of null-suite p-values")
    p_eval.add_argument("--summary", type=Path, required=True)
    p_eval.add_argument("--columns", nargs="*", default=["presence_empirical", "copynumber_empirical"]) 
    p_eval.add_argument("--bins", type=int, default=10)
    p_eval.add_argument("--alpha", type=float, default=0.05)
    p_eval.set_defaults(func=cmd_evaluate_null)

    p_cal = sub.add_parser("build-calibrator", help="Build isotonic z_beta->p calibrator from null JSONs")
    p_cal.add_argument("--null-dir", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, required=True)
    p_cal.set_defaults(func=cmd_build_calibrator)

    p_sum = sub.add_parser("summarize-og", help="Summarize a single OG JSON result")
    p_sum.add_argument("json_file")
    p_sum.add_argument("--alpha", type=float, default=0.05)
    p_sum.add_argument("--emp-alpha", type=float, default=0.1)
    p_sum.add_argument("--metrics_csv", type=str, default=None)
    p_sum.add_argument("--markdown", action="store_true")
    p_sum.set_defaults(func=cmd_summarize_og)

    # Node calibrator from pooled node_canary_null
    p_node = sub.add_parser("build-node-calibrator", help="Build isotonic z_beta->p calibrator for node tests from pooled node_canary_null")
    p_node.add_argument("--json-glob", type=str, required=True, help="Glob of JSON result files containing node_canary_null")
    p_node.add_argument("--out", type=Path, required=True)
    def _cmd(args: argparse.Namespace) -> None:
        import glob, json
        zs: List[float] = []
        for path in glob.glob(args.json_glob):
            try:
                obj = json.loads(Path(path).read_text())
            except Exception:
                continue
            nc = obj.get("node_canary_null") or {}
            arr = nc.get("zbeta") or []
            for v in arr:
                try:
                    zs.append(float(v))
                except Exception:
                    pass
        if not zs:
            raise SystemExit("No zbeta values found in node_canary_null across JSONs.")
        zs = np.array([z for z in zs if np.isfinite(z)], dtype=float)
        # For each z_i, compute mid-p upper-tail using the pooled distribution itself
        zs_sorted = np.sort(zs)
        pvals = []
        for z in zs_sorted:
            gt = int(np.sum(zs > z))
            eq = int(np.sum(zs == z))
            p = (1.0 + gt + 0.5 * eq) / (1.0 + zs.size)
            pvals.append(float(p))
        zb, pb = isotonic_decreasing_fit(zs_sorted, np.array(pvals, float))
        out = {
            "stat": "z_beta",
            "tail": "upper",
            "source": args.json_glob,
            "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "node": {"z": list(map(float, zb)), "p": list(map(float, pb))},
            "n_points": int(zs.size),
        }
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Wrote node calibrator to {args.out} (n={zs.size}, steps={len(out['node']['z'])})")
    p_node.set_defaults(func=_cmd)

    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
