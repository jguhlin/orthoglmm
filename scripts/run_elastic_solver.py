"""Run the elastic branch length solver across gene trees for a single trait.

This script fits GLMMs with learnable branch scalars, allowing the phylogeny
to adapt to trait data. This is experimental and intended for research use.

Input: prep NPZ bundle from prepare_data.py and a glob of gene trees.
Output: genome-wide stats CSV with raw z/beta/SE + branch stretching statistics.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import json

import numpy as np
import dendropy

from orthoglmm.pipeline_io import (
    load_prep_bundle,
)
from orthoglmm.predictors import generate_predictors_from_tree
from orthoglmm.solver_utils import assemble_design_matrix
from orthoglmm.elastic_phylo import ElasticPhyloKernel


def _solve_for_predictors_elastic(
    *,
    orthogroup_id: str,
    predictors: tuple[np.ndarray, np.ndarray],
    prep: dict,
    elastic_kernel: ElasticPhyloKernel,
    branch_penalty_weight: float,
    pad_length: int | None,
    predictor_source: str,
):
    """Run elastic models for a single (presence, copy) predictor pair."""

    x_presence, x_copynumber = predictors

    # For elastic solver, use base covariates (no PC fallback for now)
    extra_covs = prep.get("covariates")

    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )

    # Elastic solver doesn't support padding in the same way
    # Use actual data length
    pad_target = None

    # Elastic solver doesn't currently support weights
    # (this could be added in future)
    weights_used = None

    rows = []
    for test_mode, y_vec, family in (
        ("presence_absence", x_presence, "bernoulli"),
        ("copy_number", x_copynumber, "poisson"),
    ):
        from orthoglmm.solver_elastic import fit_glmm_laplace_elastic

        try:
            res = fit_glmm_laplace_elastic(
                x_pheno=x_pheno,
                y=np.asarray(y_vec, float),
                elastic_kernel=elastic_kernel,
                branch_penalty_weight=branch_penalty_weight,
                offset=None,
                covariates=covs,
                weights=weights_used,
                mask=None,
                family=family,
            )

            rows.append(
                {
                    "orthogroup_id": orthogroup_id,
                    "test_mode": test_mode,
                    "predictor_source": predictor_source,
                    "solver_model": "elastic",
                    "beta": res.beta,
                    "se": res.se,
                    "z_score": res.z,
                    "wald_p": res.p,
                    "converged": res.converged,
                    "hessian_ok": res.hessian_ok,
                    "sigma_phylo": res.sigma,
                    "solver_iterations": 1,  # Elastic doesn't use PQL iterations
                    # Elastic-specific fields
                    "branch_penalty": res.branch_penalty,
                    "n_branches_stretched": res.branch_summary.get("n_stretched", 0),
                    "n_branches_shrunk": res.branch_summary.get("n_shrunk", 0),
                    "mean_abs_stretch": res.branch_summary.get("mean_abs_stretch", 0),
                    "max_stretch_factor": res.branch_summary.get("max_stretch", 1.0),
                    "min_stretch_factor": res.branch_summary.get("min_stretch", 1.0),
                    "rms_stretch": res.branch_summary.get("rms_stretch", 0),
                }
            )
        except Exception as e:
            # Log error but continue processing
            import warnings

            warnings.warn(
                f"Failed to fit elastic model for {orthogroup_id} {test_mode}: {e}"
            )
            rows.append(
                {
                    "orthogroup_id": orthogroup_id,
                    "test_mode": test_mode,
                    "predictor_source": predictor_source,
                    "solver_model": "elastic",
                    "beta": np.nan,
                    "se": np.nan,
                    "z_score": np.nan,
                    "wald_p": np.nan,
                    "converged": False,
                    "hessian_ok": False,
                    "sigma_phylo": np.nan,
                    "solver_iterations": 0,
                    # Elastic-specific fields (nan for failures)
                    "branch_penalty": np.nan,
                    "n_branches_stretched": 0,
                    "n_branches_shrunk": 0,
                    "mean_abs_stretch": np.nan,
                    "max_stretch_factor": np.nan,
                    "min_stretch_factor": np.nan,
                    "rms_stretch": np.nan,
                    "error": str(e),
                }
            )
    return rows


def run_on_tree(
    tree_path: Path,
    prep: dict,
    elastic_kernel: ElasticPhyloKernel,
    branch_penalty_weight: float,
):
    """Run elastic solver on a single gene tree."""
    t = dendropy.Tree.get(
        path=str(tree_path), schema="newick", preserve_underscores=True
    )
    species_list = list(prep["species_list"])
    predictors = generate_predictors_from_tree(t, species_list)

    return _solve_for_predictors_elastic(
        orthogroup_id=tree_path.name.replace("_tree.txt", ""),
        predictors=predictors,
        prep=prep,
        elastic_kernel=elastic_kernel,
        branch_penalty_weight=branch_penalty_weight,
        pad_length=None,
        predictor_source="tree",
    )


def _create_elastic_kernel(args: argparse.Namespace) -> ElasticPhyloKernel:
    print(f"Creating elastic kernel from species tree: {args.species_tree}")
    elastic_kernel = ElasticPhyloKernel(args.species_tree, preserve_underscores=True)
    print(
        f"  Loaded tree with {elastic_kernel.n_nodes} nodes and {elastic_kernel.n_branches} branches"
    )
    return elastic_kernel


def _tree_paths_from_args(args: argparse.Namespace) -> list[Path]:
    if args.tree_glob:
        return sorted(Path(p) for p in glob.glob(args.tree_glob))
    if args.tree_list:
        with open(args.tree_list, "r") as f:
            return [Path(line.strip()) for line in f if line.strip()]
    if args.count_matrix:
        raise NotImplementedError(
            "Count matrix mode not yet supported for elastic solver. "
            "Please provide --tree-glob or --tree-list."
        )
    return []


def _process_tree_paths(
    tree_paths: list[Path],
    *,
    prep: dict,
    elastic_kernel: ElasticPhyloKernel,
    branch_penalty: float,
) -> list[dict]:
    all_rows = []
    for i, tree_path in enumerate(tree_paths):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"Processing {i + 1}/{len(tree_paths)}: {tree_path.name}")
        try:
            rows = run_on_tree(tree_path, prep, elastic_kernel, branch_penalty)
            all_rows.extend(rows)
        except Exception as e:
            import warnings

            warnings.warn(f"Failed to process {tree_path}: {e}")
            continue
    return all_rows


def _write_branch_scalars(all_rows: list[dict], out_csv: Path) -> Path | None:
    branch_data = []
    for row in all_rows:
        if "branch_scalars" in row and row.get("converged"):
            branch_data.append(
                {
                    "orthogroup_id": row["orthogroup_id"],
                    "test_mode": row["test_mode"],
                    "branch_scalars": row.get("branch_scalars", []),
                    "branch_stretch_factors": row.get("branch_stretch_factors", []),
                }
            )
    if not branch_data:
        return None
    import pandas as pd

    branch_df = pd.DataFrame(branch_data)
    branch_path = out_csv.parent / "branch_scalars.parquet"
    branch_df.to_parquet(branch_path, index=False)
    print(f"Wrote branch scalars to {branch_path}")
    return branch_path


def _write_elastic_outputs(all_rows: list[dict], args: argparse.Namespace) -> list[str]:
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(all_rows)
    if args.save_branch_scalars and all_rows:
        _write_branch_scalars(all_rows, out_csv)

    fmt = args.out_format
    written = []
    if fmt in ("csv", "both"):
        df.to_csv(out_csv, index=False)
        written.append(str(out_csv))
    if fmt in ("parquet", "both"):
        pq_path = (
            out_csv if out_csv.suffix == ".parquet" else out_csv.with_suffix(".parquet")
        )
        df.to_parquet(pq_path, index=False)
        written.append(str(pq_path))
    return written


def _write_elastic_meta(
    args: argparse.Namespace, elastic_kernel: ElasticPhyloKernel, n_trees: int
) -> None:
    meta = {
        "gene_trees": n_trees,
        "solver_type": "elastic",
        "species_tree": args.species_tree,
        "branch_penalty_weight": args.branch_penalty,
        "n_nodes": elastic_kernel.n_nodes,
        "n_branches": elastic_kernel.n_branches,
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2))


def _print_elastic_summary(all_rows: list[dict], *, save_branch_scalars: bool) -> None:
    if not all_rows:
        return
    converged_count = sum(1 for r in all_rows if r.get("converged"))
    print(f"\nSummary:")
    print(f"  Total models fit: {len(all_rows)}")
    print(f"  Converged: {converged_count} ({100*converged_count/len(all_rows):.1f}%)")
    if save_branch_scalars:
        total_stretched = sum(
            r.get("n_branches_stretched", 0) for r in all_rows if r.get("converged")
        )
        total_shrunk = sum(
            r.get("n_branches_shrunk", 0) for r in all_rows if r.get("converged")
        )
        print(f"  Total branches stretched: {total_stretched}")
        print(f"  Total branches shrunk: {total_shrunk}")


def main(args: argparse.Namespace) -> None:
    """Main entry point for elastic solver."""
    prep = load_prep_bundle(args.prep_npz)
    elastic_kernel = _create_elastic_kernel(args)
    tree_paths = _tree_paths_from_args(args)
    if not tree_paths:
        raise ValueError("No gene trees found. Check --tree-glob or --tree-list.")

    print(f"Found {len(tree_paths)} gene trees to process")
    all_rows = _process_tree_paths(
        tree_paths,
        prep=prep,
        elastic_kernel=elastic_kernel,
        branch_penalty=args.branch_penalty,
    )
    written = _write_elastic_outputs(all_rows, args)
    _write_elastic_meta(args, elastic_kernel, len(tree_paths))
    out_csv = Path(args.out_csv)
    target_desc = ", ".join(written) if written else str(out_csv)
    print(f"Wrote {target_desc} ({len(all_rows)} rows)")
    _print_elastic_summary(all_rows, save_branch_scalars=args.save_branch_scalars)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for elastic solver."""
    p = argparse.ArgumentParser(
        description="Run elastic branch length solver across gene trees (EXPERIMENTAL)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--prep-npz", required=True, help="Prep NPZ bundle from prepare_data.py"
    )
    p.add_argument(
        "--species-tree", required=True, help="Species tree in Newick format"
    )

    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--tree-glob", help="Glob for *_tree.txt files")
    group.add_argument(
        "--tree-list", help="Text file listing gene tree paths (one per line)"
    )

    p.add_argument(
        "--branch-penalty",
        type=float,
        default=0.1,
        help="L2 regularization on branch scalars (higher = less stretching)",
    )
    p.add_argument(
        "--save-branch-scalars",
        action="store_true",
        help="Save learned branch scalars to separate parquet file",
    )
    p.add_argument(
        "--out-csv", default="genome_wide_elastic_stats.csv", help="Output CSV path"
    )
    p.add_argument(
        "--out-format",
        choices=["csv", "parquet", "both"],
        default="csv",
        help="Choose CSV, Parquet, or both for the genome-wide stats output",
    )
    p.add_argument(
        "--out-meta", default="elastic_solver_meta.json", help="Metadata output path"
    )

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
