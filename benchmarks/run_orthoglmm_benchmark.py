#!/usr/bin/env python
"""Run OrthoGLMM models on simulated benchmark datasets.

This helper mirrors the main pipeline's logistic (presence) and count (copy
number) fits, but it works directly on the long-format CSV produced by
``simulate_traits.py``.  The goal is to place OrthoGLMM on equal footing with
the R wrappers (phyloglm/phylolm, brms, MCMCglmm) so we can measure accuracy
and power on identical replicates.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import math

import numpy as np
import pandas as pd

from orthoglmm.statistics import covariance_to_correlation

from orthoglmm.statistics import rank_inverse_normal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OrthoGLMM on simulated replicates")
    parser.add_argument("--input-csv", type=Path, required=True, help="Long-format CSV from simulate_traits.py")
    parser.add_argument("--species-list", type=Path, required=True, help="Species order used during simulation")
    parser.add_argument("--cov-matrix", type=Path, required=True, help="Phylogenetic covariance matrix")
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("benchmarks/results/sim_orthoglmm"),
        help="Prefix for presence/copy output CSVs (suffix _presence/_copy added)",
    )
    parser.add_argument("--mode", choices=["presence", "copy", "both"], default="both", help="Which models to run")
    parser.add_argument("--engine", choices=["svi", "laplace"], default="svi", help="Inference backend to use")
    parser.add_argument("--rep-start", type=int, default=None, help="Optional first replicate (inclusive)")
    parser.add_argument("--rep-end", type=int, default=None, help="Optional last replicate (inclusive)")
    parser.add_argument("--svi-steps", type=int, default=4000, help="SVI steps per replicate")
    parser.add_argument("--svi-step-size", type=float, default=1e-3, help="SVI optimizer step size")
    parser.add_argument("--posterior-samples", type=int, default=2000, help="Number of posterior draws")
    parser.add_argument("--svi-early-stop", action=argparse.BooleanOptionalAction, default=True, help="Enable ELBO early stopping")
    parser.add_argument("--svi-early-window", type=int, default=50, help="Window size for ELBO convergence check")
    parser.add_argument("--svi-early-tol", type=float, default=1e-3, help="Minimum ELBO improvement within the window")
    parser.add_argument("--svi-min-steps", type=int, default=200, help="Minimum steps before early stop can trigger")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0, help="Global norm clipping for SVI updates")
    parser.add_argument("--vi-guide-presence", type=str, default="meanfield", help="Guide spec for presence fits")
    parser.add_argument("--vi-guide-counts", type=str, default="meanfield", help="Guide spec for copy fits")
    parser.add_argument("--beta-prior", choices=["gaussian", "hs", "hs-reg"], default="gaussian", help="Beta prior family")
    parser.add_argument("--beta-prior-sd", type=float, default=0.5, help="Std dev for Gaussian beta prior")
    parser.add_argument("--mvn-jitter", type=float, default=1e-3, help="Diagonal jitter added inside the model")
    parser.add_argument("--laplace-refine", action=argparse.BooleanOptionalAction, default=True, help="Run Laplace refinement of beta SD")
    parser.add_argument("--likelihood-power", type=float, default=1.0, help="Scale likelihood contribution for robustness studies")
    parser.add_argument("--elbo", choices=["trace", "renyi"], default="trace", help="ELBO objective")
    parser.add_argument("--elbo-alpha", type=float, default=0.5, help="Alpha parameter when using Renyi ELBO")
    parser.add_argument("--master-seed", type=int, default=324726990, help="Deterministic seed used to derive per-replicate RNG keys")
    parser.add_argument(
        "--count-family",
        choices=["auto", "poisson", "nb", "zinb"],
        default="auto",
        help="Count model to use for copy number (auto mimics pipeline heuristics)",
    )
    parser.add_argument("--auto-od-thresh", type=float, default=1.5, help="Over-dispersion cutoff for Poisson vs NB switch")
    parser.add_argument("--auto-zi-excess", type=float, default=0.10, help="Zero-inflation excess threshold for ZINB escalation")
    parser.add_argument("--auto-zi-min-zeros", type=int, default=10, help="Minimum zeros required before considering ZINB")
    parser.add_argument("--disable-jit", action=argparse.BooleanOptionalAction, default=False, help="Disable JAX JIT for debugging")
    parser.add_argument("--threads", type=int, default=None, help="Limit CPU threads for BLAS/XLA")
    parser.add_argument("--jax-log-compiles", action=argparse.BooleanOptionalAction, default=False, help="Print JAX compile diagnostics")
    parser.add_argument("--xla-allocator", type=str, default=None, help="Override XLA_PYTHON_CLIENT_ALLOCATOR")
    parser.add_argument("--xla-mem-fraction", type=float, default=None, help="Cap client memory usage (0-1)")
    parser.add_argument("--laplace-maxiter", type=int, default=400, help="Max Newton/BFGS iterations for Laplace solver")
    parser.add_argument("--laplace-tol", type=float, default=1e-3, help="Function tolerance for Laplace solver")
    parser.add_argument("--laplace-grad-tol", type=float, default=1e-2, help="Gradient tolerance for Laplace solver")
    parser.add_argument("--laplace-ridge", type=float, default=0.10, help="Ridge penalty on beta in Laplace solver")
    parser.add_argument("--laplace-hessian-jitter", type=float, default=1e-4, help="Jitter added to Hessian during Newton updates")
    parser.add_argument("--laplace-use-newton", action=argparse.BooleanOptionalAction, default=True, help="Use Newton steps (otherwise BFGS)")
    parser.add_argument("--laplace-standardize", action=argparse.BooleanOptionalAction, default=False, help="Z-score predictors before Laplace fit")
    parser.add_argument("--laplace-compact-neff", type=float, default=0.0, help="Compact arrays when effective sample < threshold (0 disables)")
    return parser


def setup_runtime_env(args) -> "jax":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.xla_allocator:
        os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", str(args.xla_allocator))
    if args.xla_mem_fraction is not None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(args.xla_mem_fraction))
    if args.jax_log_compiles:
        os.environ.setdefault("JAX_LOG_COMPILES", "1")
    if args.threads and args.threads > 0:
        t = str(int(args.threads))
        os.environ.setdefault("OMP_NUM_THREADS", t)
        os.environ.setdefault("JAX_NUM_THREADS", t)
        prev = os.environ.get("XLA_FLAGS", "").strip()
        flag = "--xla_cpu_multi_thread_eigen=true"
        if flag not in prev:
            os.environ["XLA_FLAGS"] = (prev + (" " if prev else "") + flag).strip()

    import jax

    jax.config.update("jax_platform_name", "cpu")
    if args.disable_jit:
        jax.config.update("jax_disable_jit", True)
    return jax


def load_species(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def mix_seed(base: int, salt: int) -> int:
    return int((base ^ (salt * 0x9E3779B1)) & 0xFFFFFFFF)


def ensure_covariance(path: Path) -> np.ndarray:
    mat = np.loadtxt(path)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Covariance matrix must be square; got shape {mat.shape}")
    mat = np.asarray(mat, dtype=float)
    mat = 0.5 * (mat + mat.T)
    return mat


def auto_select_count_family(
    x_counts: np.ndarray,
    od_thresh: float,
    zi_excess_thresh: float,
    zi_min_zeros: int,
) -> Tuple[str, Dict[str, float]]:
    arr = np.asarray(x_counts, dtype=float)
    n = arr.size
    mu = float(np.mean(arr)) if n else 0.0
    var = float(np.var(arr)) if n else 0.0
    zeros = int(np.sum(arr == 0))
    p0_obs = (zeros / n) if n else 0.0
    p0_pois = float(np.exp(-mu)) if mu < 50 else 0.0
    if mu <= 1e-12:
        alpha_hat = 0.0
        p0_nb = p0_pois
        k_hat = float("inf")
    else:
        alpha_hat = max(0.0, (var - mu) / max(mu * mu, 1e-12))
        if alpha_hat <= 1e-12:
            k_hat = float("inf")
            p0_nb = p0_pois
        else:
            k_hat = 1.0 / alpha_hat
            p0_nb = float(np.exp(k_hat * (np.log(k_hat) - np.log(k_hat + mu))))
            p0_nb = float(np.clip(p0_nb, 0.0, 1.0))

    od_ratio = (var / mu) if mu > 0 else float("inf")
    chosen = "poisson" if (od_ratio <= od_thresh and p0_obs <= p0_pois + 0.05) else "nb"
    if chosen == "nb":
        zi_excess = p0_obs - p0_nb
        if zeros >= zi_min_zeros and zi_excess >= zi_excess_thresh:
            chosen = "zinb"

    diag = {
        "mu": mu,
        "var": var,
        "p0_obs": p0_obs,
        "p0_pois": p0_pois,
        "p0_nb_mom": p0_nb,
        "od_ratio": od_ratio,
        "zeros": zeros,
        "alpha_hat": alpha_hat,
        "k_hat": (None if not np.isfinite(k_hat) else k_hat),
    }
    return chosen, diag


def summarise_beta(samples: np.ndarray) -> Dict[str, float]:
    from orthoglmm.pipeline_models import _smoothed_tail_probs

    beta = np.asarray(samples, dtype=float)
    mean = float(beta.mean())
    sd = float(beta.std(ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        z = float("nan")
    else:
        z = mean / sd
    p_gt0, p_lt0 = _smoothed_tail_probs(beta)
    p_two = float(min(p_gt0, p_lt0) * 2.0)
    return {
        "beta_mean": mean,
        "beta_sd": sd,
        "z_beta": z,
        "p_gt0": float(p_gt0),
        "p_lt0": float(p_lt0),
        "p_two_sided": float(p_two),
    }


def maybe_laplace_refine(
    model_fn,
    model_args,
    vi_means: Dict[str, np.ndarray],
    likelihood_power: float,
) -> Tuple[float, float]:
    from orthoglmm.pipeline_models import _refine_beta_variance

    sd = _refine_beta_variance(
        model_fn,
        model_args,
        vi_means,
        beta_name="beta_pheno",
        likelihood_power=likelihood_power,
    )
    if not np.isfinite(sd) or sd <= 0:
        return float("nan"), float("nan")
    mean = float(np.asarray(vi_means.get("beta_pheno", 0.0)))
    return float(sd), float(mean / sd)


def run_models(args) -> None:
    setup_runtime_env(args)
    import jax.numpy as jnp
    from jax import random
    from orthoglmm.pipeline_models import (
        run_svi,
        gene_model_logistic,
        gene_model_poisson,
        gene_model_nb,
        gene_model_zinb,
    )
    fit_glmm = None
    laplace_options = None
    if args.engine == "laplace":
        from orthoglmm.solver import SolverOptions, fit_glmm_laplace

        fit_glmm = fit_glmm_laplace
        laplace_options = SolverOptions(
            ridge_lambda=float(args.laplace_ridge),
            maxiter=int(args.laplace_maxiter),
            tol=float(args.laplace_tol),
            grad_tol=float(args.laplace_grad_tol),
            hessian_jitter=float(args.laplace_hessian_jitter),
            standardize=bool(args.laplace_standardize),
            compact_if_neff_lt=float(args.laplace_compact_neff),
            use_newton=bool(args.laplace_use_newton),
        )

    df = pd.read_csv(args.input_csv)
    required_cols = {"replicate_id", "species", "trait"}
    if not required_cols.issubset(df.columns):
        missing = required_cols.difference(df.columns)
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    modes: List[str]
    if args.mode == "both":
        modes = ["presence", "copy"]
    else:
        modes = [args.mode]

    species = load_species(args.species_list)
    cov = ensure_covariance(args.cov_matrix)
    if cov.shape[0] != len(species):
        raise ValueError("Covariance dimension does not match species list length")

    cov_corr = covariance_to_correlation(cov)
    L_base = jnp.linalg.cholesky(jnp.asarray(cov, dtype=jnp.float64) + 1e-6 * jnp.eye(len(species), dtype=jnp.float64))
    L_corr = jnp.linalg.cholesky(jnp.asarray(cov_corr, dtype=jnp.float64) + 1e-6 * jnp.eye(len(species), dtype=jnp.float64))
    L_P = L_base.astype(jnp.float32)
    L_corr_P = L_corr.astype(jnp.float32)
    beta_cfg = {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)}

    rep_ids = sorted(df["replicate_id"].unique())
    if args.rep_start is not None:
        rep_ids = [r for r in rep_ids if r >= args.rep_start]
    if args.rep_end is not None:
        rep_ids = [r for r in rep_ids if r <= args.rep_end]

    output_rows: Dict[str, List[Dict[str, float]]] = {"presence": [], "copy": []}

    for rep in rep_ids:
        rep_df = df[df["replicate_id"] == rep]
        aligned = rep_df.set_index("species").reindex(species)
        if aligned.isna().any().any():
            missing = aligned[aligned.isna().any(axis=1)].index.tolist()
            raise ValueError(f"Replicate {rep} missing species entries: {missing[:5]}" + ("..." if len(missing) > 5 else ""))
        trait = aligned["trait"].to_numpy(dtype=np.float32)
        seed_base = mix_seed(int(args.master_seed) & 0xFFFFFFFF, int(rep) & 0xFFFFFFFF)

        if "presence" in modes and "gene_presence" in aligned:
            y_gene = aligned["gene_presence"].to_numpy(dtype=np.float32)
            if np.all(np.isnan(y_gene)):
                raise ValueError(f"Presence column empty for replicate {rep}")
            if args.engine == "laplace":
                start = time.time()
                res = fit_glmm(
                    jnp.asarray(trait, dtype=jnp.float64),
                    jnp.asarray(y_gene, dtype=jnp.float64),
                    L_base,
                    family="bernoulli",
                    options=laplace_options,
                )
                runtime = time.time() - start
                beta = float(res.beta)
                sd = float(res.se_beta)
                z = float(res.z_beta)
                if np.isfinite(z):
                    p_gt0 = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                else:
                    p_gt0 = float("nan")
                p_lt0 = 1.0 - p_gt0 if np.isfinite(p_gt0) else float("nan")
                row = {
                    "replicate_id": int(rep),
                    "mode": "presence",
                    "beta_mean": beta,
                    "beta_sd": sd,
                    "z_beta": z,
                    "p_gt0": p_gt0,
                    "p_lt0": p_lt0,
                    "p_two_sided": float(res.wald_p),
                    "phylo_var_mean": float(res.sigma_phylo ** 2),
                    "runtime_sec": runtime,
                    "solver_success": bool(res.success),
                    "solver_converged": bool(res.converged),
                    "solver_iters": int(res.n_iter),
                    "solver_fun": float(res.fun),
                }
                output_rows["presence"].append(row)
            else:
                rng_init = random.PRNGKey(seed_base)
                rng_pred = random.PRNGKey(mix_seed(seed_base, 0xA1))
                start = time.time()
                posterior, final_elbo, conv = run_svi(
                    gene_model_logistic,
                    jnp.asarray(y_gene, dtype=jnp.float32),
                    jnp.asarray(trait, dtype=jnp.float32),
                    L_P,
                    args.mvn_jitter,
                    beta_cfg,
                    num_steps=args.svi_steps,
                    step_size=args.svi_step_size,
                    posterior_samples=args.posterior_samples,
                    enable_early_stop=args.svi_early_stop,
                    window=args.svi_early_window,
                    tol=args.svi_early_tol,
                    min_steps=args.svi_min_steps,
                    grad_clip_norm=args.grad_clip_norm,
                    return_sites=["intercept", "beta_pheno", "phylo_var"],
                    rng_key_init=rng_init,
                    rng_key_predictive=rng_pred,
                    vi_guide=args.vi_guide_presence,
                    model_family="logistic",
                    likelihood_power=args.likelihood_power,
                    elbo_name=args.elbo,
                    elbo_alpha=args.elbo_alpha,
                )
                runtime = time.time() - start
                stats = summarise_beta(np.asarray(posterior["beta_pheno"]))
                phylo_mean = float(np.mean(np.asarray(posterior.get("phylo_var", np.nan))))
                row = {
                    "replicate_id": int(rep),
                    "mode": "presence",
                    **stats,
                    "phylo_var_mean": phylo_mean,
                    "elbo_final": float(final_elbo),
                    "steps_run": int(conv.get("steps_run", args.svi_steps)),
                    "stabilization_iter": conv.get("stabilization_iter"),
                    "stalled": bool(conv.get("stalled", False)),
                    "runtime_sec": runtime,
                }
                if args.laplace_refine:
                    vi_means = {}
                    for key in ["intercept", "beta_pheno", "phylo_var", "eps1", "eps2"]:
                        if key in posterior:
                            vi_means[key] = np.asarray(posterior[key]).mean(axis=0)
                    sd_ref, z_ref = maybe_laplace_refine(
                        gene_model_logistic,
                        (
                            jnp.asarray(y_gene, dtype=jnp.float32),
                            jnp.asarray(trait, dtype=jnp.float32),
                            L_P,
                            args.mvn_jitter,
                            beta_cfg,
                        ),
                        vi_means,
                        args.likelihood_power,
                    )
                    row["beta_sd_refined"] = sd_ref
                    row["z_beta_refined"] = z_ref
                output_rows["presence"].append(row)

        if "copy" in modes and "copy_number" in aligned:
            y_counts = aligned["copy_number"].to_numpy(dtype=np.float32)
            if np.all(np.isnan(y_counts)):
                raise ValueError(f"Copy-number column empty for replicate {rep}")
            if args.engine == "laplace":
                start = time.time()
                y_rint = rank_inverse_normal(y_counts)
                res = fit_glmm(
                    jnp.asarray(trait, dtype=jnp.float64),
                    jnp.asarray(y_rint, dtype=jnp.float64),
                    L_corr,
                    family="gaussian",
                    options=laplace_options,
                )
                runtime = time.time() - start
                beta = float(res.beta)
                sd = float(res.se_beta)
                z = float(res.z_beta)
                if np.isfinite(z):
                    p_gt0 = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                else:
                    p_gt0 = float("nan")
                p_lt0 = 1.0 - p_gt0 if np.isfinite(p_gt0) else float("nan")
                row = {
                    "replicate_id": int(rep),
                    "mode": "poisson",
                    "beta_mean": beta,
                    "beta_sd": sd,
                    "z_beta": z,
                    "p_gt0": p_gt0,
                    "p_lt0": p_lt0,
                    "p_two_sided": float(res.wald_p),
                    "phylo_var_mean": float(res.sigma_phylo ** 2),
                    "runtime_sec": runtime,
                    "solver_success": bool(res.success),
                    "solver_converged": bool(res.converged),
                    "solver_iters": int(res.n_iter),
                    "solver_fun": float(res.fun),
                    "response_transform": "rank_inverse_normal",
                }
                output_rows["copy"].append(row)
                continue

            if args.count_family == "auto":
                family, diag = auto_select_count_family(y_counts, args.auto_od_thresh, args.auto_zi_excess, args.auto_zi_min_zeros)
            else:
                family, diag = args.count_family, {}
            if family == "poisson":
                model = gene_model_poisson
                sites = ["intercept", "beta_pheno", "phylo_var"]
            elif family == "nb":
                model = gene_model_nb
                sites = ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha"]
            else:
                model = gene_model_zinb
                sites = ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha", "beta_zi", "intercept_zi"]
            rng_init = random.PRNGKey(mix_seed(seed_base, 0xA2))
            rng_pred = random.PRNGKey(mix_seed(seed_base, 0xB3))
            start = time.time()
            posterior, final_elbo, conv = run_svi(
                model,
                jnp.asarray(y_counts, dtype=jnp.float32),
                jnp.asarray(trait, dtype=jnp.float32),
                L_P,
                args.mvn_jitter,
                beta_cfg,
                num_steps=args.svi_steps,
                step_size=args.svi_step_size,
                posterior_samples=args.posterior_samples,
                enable_early_stop=args.svi_early_stop,
                window=args.svi_early_window,
                tol=args.svi_early_tol,
                min_steps=args.svi_min_steps,
                grad_clip_norm=args.grad_clip_norm,
                return_sites=sites,
                rng_key_init=rng_init,
                rng_key_predictive=rng_pred,
                vi_guide=args.vi_guide_counts,
                model_family=family,
                likelihood_power=args.likelihood_power,
                elbo_name=args.elbo,
                elbo_alpha=args.elbo_alpha,
            )
            runtime = time.time() - start
            stats = summarise_beta(np.asarray(posterior["beta_pheno"]))
            phylo_mean = float(np.mean(np.asarray(posterior.get("phylo_var", np.nan))))
            row = {
                "replicate_id": int(rep),
                "mode": family,
                **stats,
                "phylo_var_mean": phylo_mean,
                "elbo_final": float(final_elbo),
                "steps_run": int(conv.get("steps_run", args.svi_steps)),
                "stabilization_iter": conv.get("stabilization_iter"),
                "stalled": bool(conv.get("stalled", False)),
                "runtime_sec": runtime,
            }
            row.update({f"auto_{k}": v for k, v in diag.items()})
            if args.laplace_refine:
                vi_means = {}
                for key in ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha", "eps1", "eps2"]:
                    if key in posterior:
                        vi_means[key] = np.asarray(posterior[key]).mean(axis=0)
                sd_ref, z_ref = maybe_laplace_refine(
                    model,
                    (
                        jnp.asarray(y_counts, dtype=jnp.float32),
                        jnp.asarray(trait, dtype=jnp.float32),
                        L_P,
                        args.mvn_jitter,
                        beta_cfg,
                    ),
                    vi_means,
                    args.likelihood_power,
                )
                row["beta_sd_refined"] = sd_ref
                row["z_beta_refined"] = z_ref
            output_rows["copy"].append(row)

    for mode in modes:
        rows = output_rows["presence" if mode == "presence" else "copy"]
        if not rows:
            continue
        suffix = "presence" if mode == "presence" else "copy"
        out_path = args.output_prefix.parent / f"{args.output_prefix.name}_{suffix}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Wrote {len(rows)} rows to {out_path}")


def main():
    args = build_parser().parse_args()
    run_models(args)


if __name__ == "__main__":
    main()
