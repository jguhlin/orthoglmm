"""Simulate traits and gene predictors for benchmark parity runs.

Generates correlated binary traits and presence/copy-number predictors under a
Pagel-λ covariance model with controllable effect sizes and noise. The output
can feed multiple frameworks (OrthoGLMM, phyloglm, MCMCglmm, etc.).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def load_species_list(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_covariance(path: Path) -> np.ndarray:
    arr = np.loadtxt(path)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Covariance matrix must be square; got shape {arr.shape}")
    return arr


def pagel_covariance(base: np.ndarray, lam: float) -> np.ndarray:
    n = base.shape[0]
    eye = np.eye(n)
    lam = float(np.clip(lam, 0.0, 1.0))
    return lam * base + (1.0 - lam) * eye


def simulate_trait(rng: np.random.Generator, cov: np.ndarray, prevalence: float) -> tuple[np.ndarray, float]:
    n = cov.shape[0]
    latent = rng.multivariate_normal(np.zeros(n), cov)
    prevalence = float(np.clip(prevalence, 1e-3, 1.0 - 1e-3))
    thresh = float(np.quantile(latent, 1.0 - prevalence))
    trait = (latent >= thresh).astype(np.float64)
    return trait, thresh


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_presence(
    rng: np.random.Generator,
    cov: np.ndarray,
    trait: np.ndarray,
    base_rate: float,
    effect_size: float,
    noise_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = cov.shape[0]
    base_rate = float(np.clip(base_rate, 1e-3, 1.0 - 1e-3))
    logit_base = math.log(base_rate / (1.0 - base_rate))
    noise = rng.multivariate_normal(np.zeros(n), cov)
    logits = logit_base + effect_size * trait + noise_scale * noise
    probs = expit(np.clip(logits, -10.0, 10.0))
    presence = rng.binomial(1, probs).astype(np.float64)
    return presence, probs


def simulate_copy_number(
    rng: np.random.Generator,
    cov: np.ndarray,
    trait: np.ndarray,
    base_mean: float,
    effect_size: float,
    noise_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = cov.shape[0]
    base_mean = max(float(base_mean), 1e-3)
    noise = rng.multivariate_normal(np.zeros(n), cov)
    log_mu = math.log(base_mean) + effect_size * trait + noise_scale * noise
    mu = np.exp(np.clip(log_mu, -5.0, 5.0))
    copies = rng.poisson(mu)
    return copies.astype(np.float64), mu


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Simulate trait + gene predictors for benchmark parity runs")
    p.add_argument("--species-list", required=True, type=Path)
    p.add_argument("--cov-matrix", required=True, type=Path)
    p.add_argument("--n-replicates", type=int, default=10)
    p.add_argument("--lambda", dest="lam", type=float, default=0.9, help="Pagel lambda for correlated draws")
    p.add_argument("--trait-prevalence", type=float, default=0.3, help="Fraction of species marked trait-positive")
    p.add_argument("--effect-size", type=float, default=1.0, help="Effect size (beta) applied to gene predictors")
    p.add_argument("--mode", choices=["presence", "copy", "both"], default="both")
    p.add_argument("--presence-base-rate", type=float, default=0.2, help="Baseline presence probability when trait=0")
    p.add_argument("--presence-noise", type=float, default=1.0, help="Scale for correlated noise added to presence logits")
    p.add_argument("--copy-base-mean", type=float, default=2.0, help="Baseline expected copy number when trait=0")
    p.add_argument("--copy-noise", type=float, default=0.5, help="Scale for correlated noise in log copy counts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-csv", required=True, type=Path)
    p.add_argument("--summary-csv", type=Path, help="Optional path for replicate-level summary stats")
    p.add_argument("--meta-json", type=Path, help="Optional metadata JSON output")
    return p


def main(args: argparse.Namespace) -> None:
    species = load_species_list(args.species_list)
    cov = load_covariance(args.cov_matrix)
    if cov.shape[0] != len(species):
        raise ValueError(f"Covariance dimension {cov.shape[0]} does not match species list ({len(species)})")
    cov_pagel = pagel_covariance(cov, args.lam)
    rng = np.random.default_rng(args.seed)

    rows: List[Dict] = []
    summary: List[Dict] = []
    mode_presence = args.mode in ("presence", "both")
    mode_copy = args.mode in ("copy", "both")

    for rep in range(int(args.n_replicates)):
        trait, thresh = simulate_trait(rng, cov_pagel, args.trait_prevalence)
        presence = np.full_like(trait, np.nan)
        copy_num = np.full_like(trait, np.nan)
        presence_prob = np.full_like(trait, np.nan)
        copy_mean = np.full_like(trait, np.nan)

        if mode_presence:
            presence, presence_prob = simulate_presence(
                rng,
                cov_pagel,
                trait,
                args.presence_base_rate,
                args.effect_size,
                args.presence_noise,
            )

        if mode_copy:
            copy_num, copy_mean = simulate_copy_number(
                rng,
                cov_pagel,
                trait,
                args.copy_base_mean,
                args.effect_size,
                args.copy_noise,
            )

        for idx, sp in enumerate(species):
            rows.append(
                {
                    "replicate_id": rep,
                    "species": sp,
                    "trait": float(trait[idx]),
                    "gene_presence": float(presence[idx]) if mode_presence else np.nan,
                    "copy_number": float(copy_num[idx]) if mode_copy else np.nan,
                }
            )

        summary.append(
            {
                "replicate_id": rep,
                "trait_prevalence": float(trait.mean()),
                "presence_rate": float(np.nanmean(presence)) if mode_presence else np.nan,
                "copy_mean": float(np.nanmean(copy_num)) if mode_copy else np.nan,
                "threshold": thresh,
            }
        )

    df = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    if args.summary_csv:
        pd.DataFrame(summary).to_csv(args.summary_csv, index=False)
    if args.meta_json:
        meta = {
            "species_list": str(args.species_list),
            "cov_matrix": str(args.cov_matrix),
            "n_species": len(species),
            "n_replicates": int(args.n_replicates),
            "lambda": float(args.lam),
            "trait_prevalence": float(args.trait_prevalence),
            "effect_size": float(args.effect_size),
            "mode": args.mode,
            "presence_base_rate": float(args.presence_base_rate),
            "copy_base_mean": float(args.copy_base_mean),
            "seed": int(args.seed),
        }
        args.meta_json.parent.mkdir(parents=True, exist_ok=True)
        args.meta_json.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main(build_parser().parse_args())
