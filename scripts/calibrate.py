"""Calibrate genome-wide stats using lambda-matched nulls and isotonic regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import jax

from orthoglmm.nulls import (
    estimate_pagels_lambda,
    simulate_lambda_nulls,
    fit_isotonic_calibrator,
    apply_isotonic_calibrator,
)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = np.empty_like(p)
    ranked[order] = np.minimum.accumulate((p[order] * n) / (np.arange(n) + 1))[::-1][::-1]
    ranked = np.minimum(ranked, 1.0)
    return ranked


def main(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.genome_wide)
    prep_npz = np.load(args.prep_npz, allow_pickle=True)
    pheno = prep_npz["phenotype"]
    phylo_cov = prep_npz["phylo_cov"]
    n_eff = float(np.asarray(prep_npz["n_eff"]).item())

    # Observed dispersion of solver z; a red flag when >> 1
    obs_z = df["z_score"].to_numpy()
    obs_sd = float(np.std(obs_z))

    # Lambda-matched null phenotypes
    lam_hat, _ = estimate_pagels_lambda(pheno, phylo_cov)
    key = jax.random.PRNGKey(args.seed)
    null_draws = np.asarray(simulate_lambda_nulls(key, args.n_null, phylo_cov, lam_hat)).reshape(-1)
    # Convert to a null score distribution with matched scale to the observed z
    null_z = (null_draws - null_draws.mean()) / (null_draws.std() + 1e-12)
    null_z = null_z * obs_sd

    def empirical_p(obs, pool):
        pool_abs = np.abs(pool)
        pool_abs.sort()
        pvals = []
        m = pool_abs.size
        for z in np.abs(obs):
            # mid-p
            gt = m - np.searchsorted(pool_abs, z, side="right")
            eq = np.searchsorted(pool_abs, z, side="right") - np.searchsorted(pool_abs, z, side="left")
            p = (1.0 + gt + 0.5 * eq) / (1.0 + m)
            pvals.append(p)
        return np.asarray(pvals)

    use_empirical = (n_eff < 25.0) or (obs_sd > 2.0)

    if use_empirical:
        p_cal = empirical_p(obs_z, null_z)
        calib_obj = {"z": null_z.tolist(), "p": None, "mode": "empirical"}
    else:
        calib = fit_isotonic_calibrator(null_z, obs_z)
        p_cal = apply_isotonic_calibrator(obs_z, {"z": calib.z, "p": calib.p})
        calib_obj = {"z": calib.z.tolist(), "p": calib.p.tolist(), "mode": "isotonic"}

    df["p_val_calibrated"] = p_cal
    df["fdr"] = bh_fdr(p_cal)

    top = df.nsmallest(args.top_n, "p_val_calibrated")

    out_gw = Path(args.out_prefix + "_genome_wide_stats.csv")
    out_top = Path(args.out_prefix + "_top_candidates.csv")
    out_cal = Path(args.out_prefix + "_calibrator.json")
    df.to_csv(out_gw, index=False)
    top.to_csv(out_top, index=False)

    out_cal.write_text(
        json.dumps({"lambda_hat": lam_hat, "calibrator": calib_obj, "n_null": args.n_null, "obs_sd": obs_sd, "n_eff": n_eff}, indent=2)
    )
    np.save(args.out_prefix + "_null_z.npy", null_z)
    print(f"Wrote {out_gw} and {out_top}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate ridge outputs with lambda nulls")
    p.add_argument("--genome-wide", required=True)
    p.add_argument("--prep-npz", required=True)
    p.add_argument("--n-null", type=int, default=2000)
    p.add_argument("--top-n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-prefix", default="calibrated")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
