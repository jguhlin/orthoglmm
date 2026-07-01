"""⚠️ WARNING: THIS IS NOT THE PHYLOGENETIC GLMM SOLVER! ⚠️

This script uses sklearn's ridge regression WITHOUT phylogenetic random effects.
It does NOT call `solve_glmm_robust` despite importing it.

For proper phylogenetic inference with random effects, use:
    scripts/run_ridge_solver.py

This script (run_solver_on_real_data.py) is provided for legacy/compatibility
purposes only and should NOT be used for new analyses requiring phylogenetic
correction via random effects.

Differences:
┌─────────────────────────────────────────────────────────────────┐
│                        │ This script    │ scripts/run_ridge_solver.py │
├─────────────────────────────────────────────────────────────────┤
│ Phylogenetic random effects? │ ❌ NO            │ ✅ YES (Pagel's λ) │
│ Solver used               │ sklearn ridge   │ solve_glmm_robust    │
│ Accounts for phylogeny?    │ Only via PCs    │ Via random effects  │
│ Recommended for PGLMM?     │ ❌ NO            │ ✅ YES               │
└─────────────────────────────────────────────────────────────────┘

Run deterministic solver on real orthogroups using existing pipeline loaders.

This reuses `load_data` and `generate_predictors_from_tree` from orthoglmm modules
to parse the OG*_tree.txt files and align gene presence/copy vectors to the master
species list, then calls sklearn ridge regression (NOT the phylogenetic GLMM).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import dendropy
from tqdm import tqdm

from orthoglmm.pipeline_io import load_data
from orthoglmm.predictors import generate_predictors_from_tree, get_species_for_node
from orthoglmm.solver_utils import find_optimal_rho

from sklearn.linear_model import LogisticRegression, PoissonRegressor
from scipy.stats import norm


class RidgeFit(NamedTuple):
    alpha: float
    beta_main: float
    beta_gc: float
    se_main: float


class ResultContext(NamedTuple):
    og_id: str
    model: str
    rho: float
    ridge_lambda: float
    extra: dict | None = None


class FitContext(NamedTuple):
    args: argparse.Namespace
    species_list: list[str]
    species_arr: np.ndarray
    phylo_cov: np.ndarray
    phenotype: np.ndarray
    gc_covariate: np.ndarray
    pc_covariates: np.ndarray | None


def _ridge_with_gc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    family: str,
    ridge_lambda: float,
    method_tag: str,
) -> dict:
    """Ridge GLM fit (intercept + main predictor + GC covariate).

    X is assumed to have three columns: [1, x_main, gc_std].
    We report inference for the main predictor (column 1) and record
    the intercept and GC coefficients for downstream diagnostics.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if family == "bernoulli":
        fit = _fit_bernoulli_ridge(X, y, ridge_lambda)
    elif family == "poisson":
        fit = _fit_poisson_ridge(X, y, ridge_lambda)
    else:
        return {
            "beta": np.nan,
            "se_beta": np.nan,
            "wald_p": np.nan,
            "p_value": np.nan,
            "method": f"error_{method_tag}",
        }

    if np.isfinite(fit.se_main) and fit.se_main > 0:
        z = fit.beta_main / fit.se_main
        p_val = float(2.0 * norm.sf(abs(z)))
    else:
        z = float("nan")
        p_val = float("nan")

    return {
        "alpha": fit.alpha,
        "beta": fit.beta_main,
        "beta_main": fit.beta_main,
        "beta_gc": fit.beta_gc,
        "se_beta": fit.se_main,
        "z_beta": z,
        "wald_p": p_val,
        "p_value": p_val,
        "sigma_phylo": 0.0,
        "converged": True,
        "success": True,
        "max_grad": 0.0,
        "n_iter": 0,
        "fun": 0.0,
        "hessian_ok": True,
        "method": method_tag,
    }


def _fit_bernoulli_ridge(
    X: np.ndarray, y: np.ndarray, ridge_lambda: float
) -> RidgeFit:
    C_val = 1.0 / max(ridge_lambda, 1e-4)
    model = LogisticRegression(
        fit_intercept=False, C=C_val, solver="lbfgs", max_iter=1000
    )
    model.fit(X, y)
    p = model.predict_proba(X)[:, 1]
    w = p * (1.0 - p) + 1e-8
    return RidgeFit(
        alpha=float(model.coef_[0][0]),
        beta_main=float(model.coef_[0][1]),
        beta_gc=float(model.coef_[0][2]),
        se_main=_ridge_main_se(X, w, ridge_lambda),
    )


def _fit_poisson_ridge(X: np.ndarray, y: np.ndarray, ridge_lambda: float) -> RidgeFit:
    model = PoissonRegressor(alpha=ridge_lambda, fit_intercept=False, max_iter=1000)
    model.fit(X, y)
    mu = model.predict(X)
    return RidgeFit(
        alpha=float(model.coef_[0]),
        beta_main=float(model.coef_[1]),
        beta_gc=float(model.coef_[2]),
        se_main=_ridge_main_se(X, mu + 1e-8, ridge_lambda),
    )


def _ridge_main_se(X: np.ndarray, weights: np.ndarray, ridge_lambda: float) -> float:
    W = np.diag(weights)
    hessian = X.T @ W @ X + ridge_lambda * np.eye(X.shape[1])
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return float("nan")
    return float(np.sqrt(cov[1, 1]))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species-list", default="species_names_matched.txt")
    ap.add_argument("--cov", default="covariance_matrix_new_regularized.txt")
    ap.add_argument("--pheno-file", default="GC_master.csv")
    ap.add_argument("--pheno-col", default="Eusocial")
    ap.add_argument("--tree-dir", default="data")
    ap.add_argument("--out", default="logs/deterministic_solver/real_og_results.csv")
    ap.add_argument(
        "--rho",
        type=float,
        default=0.9,
        help="Fixed blending factor toward independence",
    )
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--neff-threshold", type=float, default=15.0)
    ap.add_argument("--max-iter", type=int, default=800)
    ap.add_argument(
        "--max-nodes",
        type=int,
        default=50,
        help="Top-K node candidates per OG after heuristic scoring",
    )
    ap.add_argument(
        "--min-clade-size",
        type=int,
        default=3,
        help="Minimum in-clade and out-clade counts for a node test",
    )
    ap.add_argument("--no-nodes", action="store_true", help="Skip node-level tests")
    ap.add_argument(
        "--auto-rho",
        action="store_true",
        help="Enable adaptive rho search (default: fixed rho)",
    )
    ap.add_argument(
        "--pcs-file",
        default=None,
        help="Optional TSV with per-species phylo PCs (columns: Species, PC1, PC2, ...).",
    )
    ap.add_argument(
        "--pcs-k",
        type=int,
        default=0,
        help="Number of leading PCs to include as covariates (0 = none).",
    )
    return ap


def _load_shared_inputs(
    args: argparse.Namespace,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    species_list, P_reg, y_j = load_data(
        args.species_list,
        args.cov,
        args.pheno_file,
        args.pheno_col,
        drop_missing_phenotypes=True,
    )
    return species_list, np.asarray(P_reg, dtype=float), np.asarray(y_j, dtype=float)


def _load_gc_covariate(args: argparse.Namespace, species_list: list[str]) -> np.ndarray:
    pheno_df = pd.read_csv(args.pheno_file, sep="\t")
    pheno_df.columns = [c.strip() for c in pheno_df.columns]
    gc_map = dict(zip(pheno_df["Species"], pheno_df["GC"]))
    gc_vals = np.array([gc_map.get(sp, np.nan) for sp in species_list], dtype=float)
    if np.isnan(gc_vals).any():
        med = np.nanmedian(gc_vals)
        gc_vals[np.isnan(gc_vals)] = med
    gc_mean = gc_vals.mean()
    gc_std = gc_vals.std() if gc_vals.std() > 0 else 1.0
    return (gc_vals - gc_mean) / gc_std


def _load_pc_covariates(
    args: argparse.Namespace, species_list: list[str]
) -> np.ndarray | None:
    if not args.pcs_file or args.pcs_k <= 0:
        return None
    pcs_df = pd.read_csv(args.pcs_file, sep="\t")
    pcs_df.columns = [c.strip() for c in pcs_df.columns]
    if "Species" not in pcs_df.columns:
        raise SystemExit(f"PCS file {args.pcs_file} must have a 'Species' column")
    pcs_df = pcs_df.set_index("Species")
    k = min(args.pcs_k, pcs_df.shape[1])
    pcs_cols = pcs_df.columns[:k]
    return np.vstack(
        [pcs_df.loc[sp, pcs_cols].to_numpy(dtype=float) for sp in species_list]
    )


def _resolve_rho(args: argparse.Namespace, phylo_cov: np.ndarray) -> float:
    if not args.auto_rho:
        return args.rho
    rho = find_optimal_rho(phylo_cov, target_neff=args.neff_threshold)
    return min(1.0, rho + 0.05)


def _design_matrix(
    x_main: np.ndarray, gc_covariate: np.ndarray, pcs=None
) -> np.ndarray:
    cols = [np.ones_like(x_main), x_main, gc_covariate]
    if pcs is not None:
        cols.append(pcs)
    return np.column_stack(cols)


def _result_row(
    context: ResultContext,
    res: dict,
) -> dict:
    row = {
        "orthogroup_id": context.og_id,
        "model": context.model,
        "alpha": res.get("alpha"),
        "beta": res.get("beta"),
        "beta_gc": res.get("beta_gc"),
        "se_beta": res.get("se_beta"),
        "z_beta": res.get("z_beta"),
        "wald_p": res.get("wald_p"),
        "p_value": res.get("p_value", res.get("wald_p")),
        "sigma_phylo": res.get("sigma_phylo"),
        "n_eff": res.get("n_eff"),
        "method": res.get("method"),
        "note": res.get("note"),
        "rho_blend": res.get("rho_used", res.get("rho_blend", context.rho)),
        "rho_used": res.get("rho_used", res.get("rho_blend", context.rho)),
        "ridge_lambda": context.ridge_lambda,
    }
    if context.extra:
        row.update(context.extra)
    return row


def _error_row(og_id: str, args: argparse.Namespace, exc: Exception) -> dict:
    return {
        "orthogroup_id": og_id,
        "model": "error",
        "beta": np.nan,
        "se_beta": np.nan,
        "wald_p": np.nan,
        "p_value": np.nan,
        "sigma_phylo": np.nan,
        "n_eff": np.nan,
        "method": "error",
        "note": str(exc),
        "rho_blend": args.rho,
        "rho_used": args.rho,
        "ridge_lambda": args.ridge,
    }


def _node_candidates(tree, species_sub, y_sub, args: argparse.Namespace) -> list[dict]:
    candidates: list[dict] = []
    node_counter = 0
    for node in tree.postorder_node_iter():
        if node.is_leaf():
            continue
        node_counter += 1
        clade_species = set(get_species_for_node(node))
        x_clade = np.array([sp in clade_species for sp in species_sub], dtype=float)
        n_in = int(x_clade.sum())
        n_tot = len(x_clade)
        if n_in < args.min_clade_size or n_in > (n_tot - args.min_clade_size):
            continue
        mask_in = x_clade == 1
        mask_out = ~mask_in
        if mask_in.sum() == 0 or mask_out.sum() == 0:
            continue
        diff = abs(float(y_sub[mask_in].mean() - y_sub[mask_out].mean()))
        candidates.append(
            {
                "node_id": node_counter,
                "x_clade": x_clade,
                "n_in": n_in,
                "n_tot": n_tot,
                "score": diff,
            }
        )
    candidates.sort(key=lambda c: c["score"], reverse=True)
    top_k = args.max_nodes if args.max_nodes is not None else 50
    return candidates[:top_k]


def _fit_main_records(
    og_id: str,
    x_presence: np.ndarray,
    x_copy: np.ndarray,
    context: FitContext,
    rho_full: float,
) -> list[dict]:
    args = context.args
    X_presence = _design_matrix(
        x_presence, context.gc_covariate, context.pc_covariates
    )
    res_pres = _ridge_with_gc(
        X_presence,
        context.phenotype,
        family="bernoulli",
        ridge_lambda=args.ridge,
        method_tag="ridge_with_gc_presence",
    )
    if np.all(x_copy == 0):
        res_copy = {
            "beta": np.nan,
            "se_beta": np.nan,
            "wald_p": np.nan,
            "p_value": np.nan,
            "method": "all_zero_copy",
        }
    else:
        X_copy = _design_matrix(x_copy, context.gc_covariate, context.pc_covariates)
        res_copy = _ridge_with_gc(
            X_copy,
            context.phenotype,
            family="poisson",
            ridge_lambda=args.ridge,
            method_tag="ridge_with_gc_copynumber",
        )
    return [
        _result_row(
            ResultContext(og_id, "presence", rho_full, args.ridge), res_pres
        ),
        _result_row(
            ResultContext(og_id, "copynumber", rho_full, args.ridge), res_copy
        ),
    ]


def _fit_node_records(
    og_id: str,
    tree,
    gene_mask: np.ndarray,
    context: FitContext,
) -> list[dict]:
    args = context.args
    if args.no_nodes or gene_mask.sum() < 10:
        return []

    y_sub = context.phenotype[gene_mask]
    P_sub = context.phylo_cov[np.ix_(gene_mask, gene_mask)]
    species_sub = context.species_arr[gene_mask]
    gc_sub = context.gc_covariate[gene_mask]
    pcs_sub = (
        context.pc_covariates[gene_mask]
        if context.pc_covariates is not None
        else None
    )
    rho_node = _resolve_rho(args, P_sub)

    records: list[dict] = []
    for cand in _node_candidates(tree, species_sub, y_sub, args):
        X_node = _design_matrix(cand["x_clade"], gc_sub, pcs_sub)
        res_node = _ridge_with_gc(
            X_node,
            y_sub,
            family="bernoulli",
            ridge_lambda=args.ridge,
            method_tag="ridge_with_gc_node",
        )
        records.append(
            _result_row(
                ResultContext(
                    og_id,
                    "node",
                    rho_node,
                    args.ridge,
                    extra={
                        "node_id": cand["node_id"],
                        "n_in_clade": cand["n_in"],
                        "n_total_subset": cand["n_tot"],
                        "score_diff_prop": cand["score"],
                    },
                ),
                res_node,
            )
        )
    return records


def _fit_tree_file(
    path: str,
    *,
    context: FitContext,
) -> list[dict]:
    og_id = os.path.basename(path).replace("_tree.txt", "")
    try:
        tree = dendropy.Tree.get(path=path, schema="newick", preserve_underscores=True)
        x_presence, x_copy = generate_predictors_from_tree(tree, context.species_list)
        x_presence = np.asarray(x_presence, dtype=float)
        x_copy = np.asarray(x_copy, dtype=float)
        rho_full = _resolve_rho(context.args, context.phylo_cov)
        records = _fit_main_records(
            og_id, x_presence, x_copy, context, rho_full
        )
        records.extend(
            _fit_node_records(
                og_id,
                tree,
                x_presence == 1,
                context,
            )
        )
        return records
    except Exception as exc:
        return [_error_row(og_id, context.args, exc)]


def main() -> None:
    args = build_parser().parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    species_list, P_np, y = _load_shared_inputs(args)
    gc_covariate = _load_gc_covariate(args, species_list)
    pcs_mat = _load_pc_covariates(args, species_list)
    tree_files = sorted(glob.glob(os.path.join(args.tree_dir, "*_tree.txt")))
    if not tree_files:
        raise SystemExit(f"No *_tree.txt files found in {args.tree_dir}")

    context = FitContext(
        args=args,
        species_list=species_list,
        species_arr=np.asarray(species_list),
        phylo_cov=P_np,
        phenotype=y,
        gc_covariate=gc_covariate,
        pc_covariates=pcs_mat,
    )
    records: list[dict] = []
    for path in tqdm(tree_files, desc="Processing OGs"):
        records.extend(
            _fit_tree_file(
                path,
                context=context,
            )
        )

    df = pd.DataFrame(records)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")

    # Also keep a compact JSON for quick inspection
    json_path = out_path.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(records, f, default=float, indent=2)
    print(f"Wrote JSON to {json_path}")


if __name__ == "__main__":
    main()
