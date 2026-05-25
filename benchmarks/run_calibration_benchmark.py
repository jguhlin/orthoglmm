#!/usr/bin/env python3
"""Run a controlled null-calibration benchmark for the deterministic pipeline.

This script generates a matrix-mode benchmark dataset where orthogroup counts
are simulated independently of the trait under a configurable covariance
structure. It then runs the same prepare -> solve -> calibrate workflow used by
the deterministic DAG and summarizes lambda/uniformity diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orthoglmm.qq_plots import _lambda_gc_from_p
from orthoglmm.tools import _summarize_uniform_pvalues


def pagel_covariance(base: np.ndarray, lam: float) -> np.ndarray:
    lam = float(np.clip(lam, 0.0, 1.0))
    eye = np.eye(base.shape[0], dtype=float)
    return lam * np.asarray(base, dtype=float) + (1.0 - lam) * eye


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_or_make_species(args: argparse.Namespace) -> list[str]:
    if args.species_list:
        return [line.strip() for line in Path(args.species_list).read_text().splitlines() if line.strip()]
    return [f"SP{i:03d}" for i in range(args.n_species)]


def load_or_make_cov(args: argparse.Namespace, n_species: int) -> np.ndarray:
    if args.cov_matrix:
        cov = np.loadtxt(args.cov_matrix)
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (n_species, n_species):
            raise ValueError(f"covariance shape {cov.shape} does not match n_species={n_species}")
        return cov
    return np.eye(n_species, dtype=float)


def simulate_trait(rng: np.random.Generator, cov: np.ndarray, prevalence: float) -> np.ndarray:
    prevalence = float(np.clip(prevalence, 1e-3, 1.0 - 1e-3))
    latent = rng.multivariate_normal(np.zeros(cov.shape[0]), cov)
    threshold = float(np.quantile(latent, 1.0 - prevalence))
    return (latent >= threshold).astype(float)


def simulate_null_counts(
    rng: np.random.Generator,
    cov: np.ndarray,
    n_families: int,
    presence_noise: float,
    copy_noise: float,
) -> pd.DataFrame:
    n_species = cov.shape[0]
    rows: list[list[object]] = []

    for fam_idx in range(n_families):
        family_id = f"OG{fam_idx:05d}"
        counts = None
        for _ in range(200):
            base_rate = float(rng.uniform(0.2, 0.8))
            logit_base = math.log(base_rate / (1.0 - base_rate))
            base_copy = float(rng.uniform(0.5, 2.5))

            z_presence = rng.multivariate_normal(np.zeros(n_species), cov)
            presence_prob = expit(np.clip(logit_base + presence_noise * z_presence, -8.0, 8.0))
            presence = rng.binomial(1, presence_prob, size=n_species).astype(int)
            if presence.sum() == 0 or presence.sum() == n_species:
                continue

            z_copy = rng.multivariate_normal(np.zeros(n_species), cov)
            mu = np.exp(np.clip(math.log(base_copy) + copy_noise * z_copy, -4.0, 4.0))
            positive_counts = 1 + rng.poisson(mu, size=n_species)
            counts_try = presence * positive_counts
            if np.unique(counts_try).size < 2:
                continue
            counts = counts_try.astype(int)
            break

        if counts is None:
            raise RuntimeError(f"failed to simulate nondegenerate family {family_id}")
        rows.append([family_id, *counts.tolist()])

    cols = ["OG", *[f"col_{i}" for i in range(n_species)]]
    return pd.DataFrame(rows, columns=cols)


def write_inputs(args: argparse.Namespace, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    species = load_or_make_species(args)
    cov_base = load_or_make_cov(args, len(species))
    cov = pagel_covariance(cov_base, args.pagel_lambda)
    trait = simulate_trait(rng, cov, args.trait_prevalence)
    counts = simulate_null_counts(
        rng,
        cov,
        n_families=args.n_families,
        presence_noise=args.presence_noise,
        copy_noise=args.copy_noise,
    )
    counts.columns = ["OG", *species]

    species_path = out_dir / "species.txt"
    cov_path = out_dir / "cov.txt"
    pheno_path = out_dir / "pheno.tsv"
    counts_path = out_dir / "counts.tsv"
    manifest_path = out_dir / "benchmark_manifest.json"

    species_path.write_text("\n".join(species) + "\n", encoding="utf-8")
    np.savetxt(cov_path, cov, fmt="%.8f")
    pd.DataFrame(
        {
            "Species": species,
            args.phenotype_column: ["yes" if v > 0 else "no" for v in trait],
        }
    ).to_csv(pheno_path, sep="\t", index=False)
    counts.to_csv(counts_path, sep="\t", index=False)

    manifest = {
        "n_species": len(species),
        "n_families": int(args.n_families),
        "seed": int(args.seed),
        "trait_prevalence": float(args.trait_prevalence),
        "pagel_lambda": float(args.pagel_lambda),
        "presence_noise": float(args.presence_noise),
        "copy_noise": float(args.copy_noise),
        "species_list": str(species_path),
        "cov_matrix": str(cov_path),
        "phenotype_file": str(pheno_path),
        "count_matrix": str(counts_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {
        "species": species_path,
        "cov": cov_path,
        "pheno": pheno_path,
        "counts": counts_path,
        "manifest": manifest_path,
    }


def run_cmd(cmd: list[str], cwd: Path, log_path: Path) -> float:
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - start
    log_path.write_text(
        json.dumps(
            {
                "cmd": cmd,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "elapsed_sec": elapsed,
            },
            indent=2,
        )
    )
    if proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{proc.stderr}")
    return elapsed


def summarize_results(out_dir: Path, args: argparse.Namespace, timings: dict[str, float]) -> tuple[pd.DataFrame, dict]:
    stats_path = out_dir / "calibrated_genome_wide_stats.csv"
    cal_path = out_dir / "calibrated_calibrator.json"
    df = pd.read_csv(stats_path)
    calibrator = json.loads(cal_path.read_text())

    rows: list[dict[str, object]] = []
    for mode, sub in df.groupby("test_mode"):
        raw_p = sub["p_value_raw"].to_numpy(dtype=float)
        cal_p = sub["p_val_calibrated"].to_numpy(dtype=float)
        raw_summary = _summarize_uniform_pvalues(f"{mode}_raw", raw_p, bins=args.summary_bins, alpha=0.05)
        cal_summary = _summarize_uniform_pvalues(f"{mode}_cal", cal_p, bins=args.summary_bins, alpha=0.05)
        rows.append(
            {
                "test_mode": mode,
                "rows": len(sub),
                "lambda_raw_from_p": _lambda_gc_from_p(raw_p),
                "lambda_cal_from_p": _lambda_gc_from_p(cal_p),
                "lambda_gc_raw_col": float(sub["lambda_gc_raw"].iloc[0]),
                "lambda_gc_cal_col": float(sub["lambda_gc_calibrated"].iloc[0]),
                "raw_ks_p": raw_summary["ks_p"],
                "raw_chi2_p": raw_summary["chi2_p"],
                "cal_ks_p": cal_summary["ks_p"],
                "cal_chi2_p": cal_summary["chi2_p"],
                "cal_p_min": float(np.nanmin(cal_p)),
                "cal_p_max": float(np.nanmax(cal_p)),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("test_mode").reset_index(drop=True)
    summary_json = {
        "benchmark_dir": str(out_dir),
        "calibration_backend": calibrator.get("calibration_backend"),
        "diagnostic_only": calibrator.get("diagnostic_only"),
        "timings_sec": timings,
        "modes": summary_df.to_dict(orient="records"),
    }
    return summary_df, summary_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a controlled null-calibration benchmark")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--species-list", type=Path, default=None, help="Optional species list to reuse")
    p.add_argument("--cov-matrix", type=Path, default=None, help="Optional covariance matrix to reuse")
    p.add_argument("--n-species", type=int, default=8, help="Species count when generating synthetic inputs")
    p.add_argument("--n-families", type=int, default=24, help="Number of null orthogroups to simulate")
    p.add_argument("--trait-prevalence", type=float, default=0.5)
    p.add_argument("--pagel-lambda", type=float, default=1.0)
    p.add_argument("--presence-noise", type=float, default=0.9)
    p.add_argument("--copy-noise", type=float, default=0.5)
    p.add_argument("--phenotype-column", default="Trait")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ridge-lambda", type=float, default=0.05)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument("--neff-threshold", type=float, default=2.0)
    p.add_argument("--solver-null-ogs", type=int, default=8)
    p.add_argument("--solver-null-perms", type=int, default=4)
    p.add_argument("--solver-null-scheme", choices=["iid", "clade"], default="iid")
    p.add_argument("--summary-bins", type=int, default=10)
    return p


def main(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    paths = write_inputs(args, out_dir)

    prep_npz = out_dir / "prep.npz"
    stats_csv = out_dir / "stats.csv"
    qq_dir = out_dir / "qq"
    timings: dict[str, float] = {}

    timings["prepare"] = run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_data.py"),
            "--species-list",
            str(paths["species"]),
            "--cov-matrix",
            str(paths["cov"]),
            "--phenotype-file",
            str(paths["pheno"]),
            "--phenotype-column",
            args.phenotype_column,
            "--pc-k",
            "0",
            "--out-prefix",
            str(out_dir / "prep"),
        ],
        cwd=REPO_ROOT,
        log_path=out_dir / "prepare.log.json",
    )

    timings["solve"] = run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_ridge_solver.py"),
            "--prep-npz",
            str(prep_npz),
            "--count-matrix",
            str(paths["counts"]),
            "--count-matrix-sep",
            "\t",
            "--ridge-lambda",
            str(args.ridge_lambda),
            "--rho-blend",
            str(args.rho_blend),
            "--neff-threshold",
            str(args.neff_threshold),
            "--out-csv",
            str(stats_csv),
            "--out-meta",
            str(out_dir / "solver_meta.json"),
        ],
        cwd=REPO_ROOT,
        log_path=out_dir / "solve.log.json",
    )

    timings["calibrate"] = run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "calibrate.py"),
            "--genome-wide",
            str(stats_csv),
            "--prep-npz",
            str(prep_npz),
            "--calibration-backend",
            "solver_permutation",
            "--count-matrix",
            str(paths["counts"]),
            "--count-matrix-sep",
            "\t",
            "--solver-null-ogs",
            str(args.solver_null_ogs),
            "--solver-null-perms",
            str(args.solver_null_perms),
            "--solver-null-scheme",
            args.solver_null_scheme,
            "--ridge-lambda",
            str(args.ridge_lambda),
            "--rho-blend",
            str(args.rho_blend),
            "--neff-threshold",
            str(args.neff_threshold),
            "--top-n",
            "20",
            "--out-prefix",
            str(out_dir / "calibrated"),
        ],
        cwd=REPO_ROOT,
        log_path=out_dir / "calibrate.log.json",
    )

    timings["qq"] = run_cmd(
        [
            sys.executable,
            "-m",
            "orthoglmm.qq_plots",
            "--summary_csv",
            str(out_dir / "calibrated_genome_wide_stats.csv"),
            "--outdir",
            str(qq_dir),
        ],
        cwd=REPO_ROOT,
        log_path=out_dir / "qq.log.json",
    )

    summary_df, summary_json = summarize_results(out_dir, args, timings)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2))
    print(f"Wrote benchmark artifacts under {out_dir}")


if __name__ == "__main__":
    main(build_parser().parse_args())
