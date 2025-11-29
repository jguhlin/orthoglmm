"""Run the JAX ridge solver across gene trees for a single trait.

Input: prep NPZ bundle from prepare_data.py and a glob of gene trees.
Output: genome-wide stats CSV with raw z/beta/SE per test_mode (presence, copynumber).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import json

import numpy as np
import dendropy

from orthoglmm.pipeline import generate_predictors_from_tree
from orthoglmm.pipeline_io import load_count_matrix, matrix_to_predictors
from orthoglmm.solver import solve_glmm_robust, assemble_design_matrix


def run_on_tree(tree_path: Path, prep: dict, ridge_lambda: float, neff_threshold: float, rho: float, pad_length: int | None):
    t = dendropy.Tree.get(path=str(tree_path), schema="newick", preserve_underscores=True)
    species_list = list(prep["species_list"])
    x_presence, x_copynumber = generate_predictors_from_tree(t, species_list)

    use_pc = False
    pcs = prep.get("pc_covariates", None)
    if pcs is not None and pcs.size > 0 and prep.get("n_eff", np.nan) < neff_threshold:
        use_pc = True

    rows = []
    pad_target = pad_length if pad_length and pad_length > 0 else int(len(prep["phenotype"]))
    for test_mode, y_vec, family in (
        ("presence_absence", x_presence, "bernoulli"),
        ("copy_number", x_copynumber, "poisson"),
    ):
        base_covs = prep.get("covariates")
        extra_covs = base_covs
        if use_pc:
            extra_covs = pcs if base_covs is None else np.column_stack([base_covs, pcs])

        x_pheno, covs = assemble_design_matrix(
            prep["phenotype"],
            busco_completeness=prep.get("busco"),
            extra_covariates=extra_covs,
        )

        # Weighted (bridge) run unless using PC fallback
        weights_used = None if use_pc else prep.get("bridge_weights")
        res_w = solve_glmm_robust(
            x_pheno,
            np.asarray(y_vec, float),
            prep["phylo_cov"],
            covariates=covs,
            weights=weights_used,
            family=family,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            rho_blend=rho,
            pad_to_n=pad_target,
        )

        # Unweighted comparator for bridge impact (only when bridge applied)
        res_uw = solve_glmm_robust(
            x_pheno,
            np.asarray(y_vec, float),
            prep["phylo_cov"],
            covariates=covs,
            weights=None,
            family=family,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            rho_blend=rho,
            pad_to_n=pad_target,
        ) if not use_pc else res_w

        rows.append(
            {
                "orthogroup_id": tree_path.name.replace("_tree.txt", ""),
                "test_mode": test_mode,
                "predictor_source": "tree",
                "solver_model": ("pc_ridge" if use_pc else res_w.get("method", "weighted_ridge")),
                "beta": res_w.get("beta"),
                "se": res_w.get("se_beta"),
                "z_score": res_w.get("z_beta"),
                "wald_p": res_w.get("wald_p"),
                "converged": res_w.get("converged"),
                "n_eff": res_w.get("n_eff"),
                "rho_used": res_w.get("rho_used"),
                "z_score_weighted": res_w.get("z_beta"),
                "z_score_unweighted": res_uw.get("z_beta"),
                "bridge_applied": bool(weights_used is not None),
                "solver_method": res_w.get("solver_method"),
                "solver_iterations": res_w.get("solver_iterations"),
                "solver_condition": res_w.get("solver_condition"),
                "response_transform": res_w.get("transform"),
            }
        )
    return rows


def main(args: argparse.Namespace) -> None:
    prep_npz = np.load(args.prep_npz, allow_pickle=True)
    prep = {k: prep_npz[k] for k in prep_npz.files}
    prep["species_list"] = prep["species_list"].tolist()
    prep["covariates"] = prep.get("covariates", None)
    if prep["covariates"] is not None and prep["covariates"].size == 0:
        prep["covariates"] = None
    prep["busco"] = prep.get("busco", None)
    if prep["busco"] is not None and prep["busco"].size == 0:
        prep["busco"] = None
    prep["pc_covariates"] = prep.get("pc_covariates", None)
    if prep["pc_covariates"] is not None and prep["pc_covariates"].size == 0:
        prep["pc_covariates"] = None
    prep["n_eff"] = float(prep.get("n_eff", [np.nan])[0]) if "n_eff" in prep else np.nan

    # Basic alignment checks: phenotype, covariance, and species_list should agree.
    n_species = len(prep["species_list"])
    phy = prep.get("phylo_cov")
    pheno = prep.get("phenotype")
    if phy is None or pheno is None:
        raise ValueError("prep_npz is missing required keys 'phylo_cov' or 'phenotype'.")
    if phy.shape[0] != n_species or phy.shape[1] != n_species:
        raise ValueError(
            f"Mismatch between phylo_cov shape {phy.shape} and species_list length {n_species}."
        )
    if len(pheno) != n_species:
        raise ValueError(
            f"Mismatch between phenotype length {len(pheno)} and species_list length {n_species}."
        )

    all_rows = []
    tree_paths: list[Path] = []
    n_families = 0
    if getattr(args, "count_matrix", None):
        family_ids, counts = load_count_matrix(args.count_matrix, prep["species_list"], sep=args.count_matrix_sep)
        n_families = len(family_ids)
        pad_target = args.pad_length if args.pad_length and args.pad_length > 0 else int(len(prep["phenotype"]))
        for fam_id, row in zip(family_ids, counts):
            x_presence, x_copynumber = matrix_to_predictors(row)

            use_pc = False
            pcs = prep.get("pc_covariates", None)
            if pcs is not None and pcs.size > 0 and prep.get("n_eff", np.nan) < args.neff_threshold:
                use_pc = True

            pad_target_local = pad_target
            for test_mode, y_vec, family in (
                ("presence_absence", x_presence, "bernoulli"),
                ("copy_number", x_copynumber, "poisson"),
            ):
                base_covs = prep.get("covariates")
                extra_covs = base_covs
                if use_pc:
                    extra_covs = pcs if base_covs is None else np.column_stack([base_covs, pcs])

                x_pheno, covs = assemble_design_matrix(
                    prep["phenotype"],
                    busco_completeness=prep.get("busco"),
                    extra_covariates=extra_covs,
                )

                weights_used = None if use_pc else prep.get("bridge_weights")
                res_w = solve_glmm_robust(
                    x_pheno,
                    np.asarray(y_vec, float),
                    prep["phylo_cov"],
                    covariates=covs,
                    weights=weights_used,
                    family=family,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho_blend=args.rho_blend,
                    pad_to_n=pad_target_local,
                )

                res_uw = solve_glmm_robust(
                    x_pheno,
                    np.asarray(y_vec, float),
                    prep["phylo_cov"],
                    covariates=covs,
                    weights=None,
                    family=family,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho_blend=args.rho_blend,
                    pad_to_n=pad_target_local,
                ) if not use_pc else res_w

                all_rows.append(
                    {
                        "orthogroup_id": fam_id,
                        "test_mode": test_mode,
                        "predictor_source": "matrix",
                        "solver_model": ("pc_ridge" if use_pc else res_w.get("method", "weighted_ridge")),
                        "beta": res_w.get("beta"),
                        "se": res_w.get("se_beta"),
                        "z_score": res_w.get("z_beta"),
                        "wald_p": res_w.get("wald_p"),
                        "converged": res_w.get("converged"),
                        "n_eff": res_w.get("n_eff"),
                        "rho_used": res_w.get("rho_used"),
                        "z_score_weighted": res_w.get("z_beta"),
                        "z_score_unweighted": res_uw.get("z_beta"),
                        "bridge_applied": bool(weights_used is not None),
                        "solver_method": res_w.get("solver_method"),
                        "solver_iterations": res_w.get("solver_iterations"),
                        "solver_condition": res_w.get("solver_condition"),
                        "response_transform": res_w.get("transform"),
                    }
                )
    else:
        if args.gene_tree_list:
            with open(args.gene_tree_list, "r", encoding="utf-8") as fh:
                entries = [line.strip() for line in fh if line.strip()]
            tree_paths = [Path(entry) for entry in entries]
        else:
            tree_paths = sorted([Path(p) for p in glob.glob(args.gene_tree_glob)])
        if not tree_paths:
            raise ValueError("No gene tree files found. Check --gene-tree-glob/--gene-tree-list inputs.")
        for p in tree_paths:
            all_rows.extend(run_on_tree(p, prep, args.ridge_lambda, args.neff_threshold, args.rho_blend, args.pad_length))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(all_rows)
    fmt = args.out_format
    written = []
    if fmt in ("csv", "both"):
        df.to_csv(out_csv, index=False)
        written.append(str(out_csv))
    if fmt in ("parquet", "both"):
        pq_path = out_csv if out_csv.suffix == ".parquet" else out_csv.with_suffix(".parquet")
        df.to_parquet(pq_path, index=False)
        written.append(str(pq_path))
    meta = {
        "gene_trees": len(tree_paths),
        "families_matrix": int(n_families),
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "rho_blend": args.rho_blend,
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2))
    target_desc = ", ".join(written) if written else str(out_csv)
    print(f"Wrote {target_desc} ({len(all_rows)} rows)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run ridge solver across gene trees or count matrices")
    p.add_argument("--prep-npz", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--gene-tree-glob", help="Glob for *_tree.txt files")
    group.add_argument("--gene-tree-list", help="Text file listing gene tree paths (one per line)")
    group.add_argument("--count-matrix", help="Tabular gene-family-by-species counts (first column IDs, others species)")
    p.add_argument("--count-matrix-sep", default=None, help="Field separator for --count-matrix (default: auto-detect)")
    p.add_argument("--ridge-lambda", type=float, default=0.25)
    p.add_argument("--neff-threshold", type=float, default=15.0)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument("--pad-length", type=int, default=0, help="Pad inputs to this many species for JAX compilation (0=auto)")
    p.add_argument("--out-csv", default="genome_wide_stats.csv")
    p.add_argument("--out-format", choices=["csv", "parquet", "both"], default="csv", help="Choose CSV, Parquet, or both for the genome-wide stats output")
    p.add_argument("--out-meta", default="solver_meta.json")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
