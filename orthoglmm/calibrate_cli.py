"""Command-line parser for calibration runs."""

from __future__ import annotations

import argparse


def _add_core_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--genome-wide", required=True)
    parser.add_argument("--prep-npz", required=True)
    parser.add_argument(
        "--trait-name",
        default=None,
        help="Optional trait label to write into calibrated result rows when the input table lacks a trait column",
    )
    parser.add_argument(
        "--calibration-backend",
        choices=["parametric", "solver_permutation"],
        default="parametric",
        help="Calibration backend; preferred current choice is explicit solver_permutation, while parametric remains legacy diagnostic-only",
    )
    parser.add_argument(
        "--n-null",
        type=int,
        default=200000,
        help="Number of Pagel-\N{GREEK SMALL LETTER LAMDA} null phenotypes to draw (shared across test modes)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=2000,
        help="Number of rows to keep in the top-candidates CSV (full genome-wide CSV always emitted)",
    )
    parser.add_argument(
        "--null-batch-size",
        type=int,
        default=10000,
        help="Number of phenotypes to simulate per batch when streaming null draws",
    )
    parser.add_argument(
        "--skip-null-parquet",
        action="store_true",
        help="Disable writing streamed normalized null chunks to Parquet",
    )

def _add_parametric_null_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--null-mode",
        choices=["pagel", "iid", "clade", "mix"],
        default="pagel",
        help="Null draw strategy; mix lets you specify multiple modes via --null-mix",
    )
    parser.add_argument(
        "--null-mix",
        default=None,
        help="Comma-separated list of null modes when --null-mode=mix (e.g., pagel,iid,clade)",
    )
    parser.add_argument(
        "--species-tree",
        default=None,
        help="Species tree (Newick) required for clade null mode",
    )
    parser.add_argument(
        "--clade-blocks",
        type=int,
        default=16,
        help="Target number of monophyletic blocks for clade null mode",
    )
    parser.add_argument(
        "--clade-noise",
        type=float,
        default=0.1,
        help="Extra iid noise added to clade null draws",
    )


def _add_solver_null_task_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--solver-null-ogs",
        type=int,
        default=400,
        help="Number of orthogroups to sample for solver-permutation calibration",
    )
    parser.add_argument(
        "--solver-null-perms",
        type=int,
        default=0,
        help="Permutations per sampled orthogroup for solver-permutation calibration",
    )
    parser.add_argument(
        "--solver-null-task",
        choices=["full", "fit", "apply"],
        default="full",
        help="Run calibration end-to-end, write null z shards only, or apply precomputed null z shards",
    )
    parser.add_argument(
        "--solver-null-chunk-index",
        type=int,
        default=0,
        help="0-based null task chunk index for --solver-null-task=fit",
    )
    parser.add_argument(
        "--solver-null-n-chunks",
        type=int,
        default=1,
        help="Total null task chunks for --solver-null-task=fit",
    )
    parser.add_argument(
        "--solver-null-workers",
        type=int,
        default=1,
        help="Local worker processes for packed --solver-null-task=fit chunk execution",
    )
    parser.add_argument(
        "--solver-null-output-dir",
        default=None,
        help="Directory for deterministic packed fit outputs named chunk{index}.parquet",
    )
    parser.add_argument(
        "--solver-null-chunk-indices",
        default=None,
        help="Comma/range chunk indices for packed fit runs, e.g. 0,1,5-9",
    )
    parser.add_argument(
        "--solver-null-output",
        default=None,
        help="Null z shard output path for --solver-null-task=fit (.parquet or .csv)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip valid completed solver-null fit chunks with matching metadata",
    )
    parser.add_argument(
        "--solver-null-dedup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable exact response-vector deduplication within solver-null fit chunks",
    )
    parser.add_argument(
        "--solver-null-pool-plan",
        default=None,
        help="Advanced JSON pool plan limiting fit tasks to requested mode:bin null depths",
    )
    parser.add_argument(
        "--solver-null-input",
        action="append",
        default=None,
        help="Null z shard input/glob for --solver-null-task=apply (.parquet or .csv); may be repeated",
    )


def _add_solver_null_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--solver-null-scheme",
        choices=[
            "iid",
            "clade",
            "fixed_trait_clade",
            "phylo_matched",
            "liability",
            "rank_match",
        ],
        default="iid",
        help="Null scheme for solver-permutation calibration; fixed_trait_clade keeps the phenotype fixed and clade-shuffles OG responses",
    )
    parser.add_argument(
        "--solver-null-binning",
        choices=["auto", "global", "matched", "hybrid"],
        default="auto",
        help=(
            "Pool solver nulls globally, by representative OG bins, or hybrid "
            "(matched presence/absence, global copy-number); auto uses hybrid "
            "for fixed_trait_clade, matched for phylo_matched, and global otherwise"
        ),
    )
    parser.add_argument(
        "--solver-null-min-pool",
        type=int,
        default=10,
        help="Minimum pooled null z count required before fitting isotonic in solver-permutation mode",
    )
    parser.add_argument(
        "--solver-presence-bins",
        type=int,
        default=20,
        help="Prevalence bins for matched presence/absence calibration",
    )
    parser.add_argument(
        "--solver-copy-bins",
        type=int,
        default=3,
        help="Mean-count and zero-fraction bins per axis for matched copy-number calibration",
    )
    parser.add_argument(
        "--solver-reps-per-bin",
        type=int,
        default=3,
        help="Maximum representative orthogroups per non-empty calibration bin",
    )
    parser.add_argument(
        "--solver-representative-min-raw-p",
        type=float,
        default=0.0,
        help="For matched solver nulls, prefer representative OGs with raw p at or above this threshold within each bin; fallback uses highest raw p available",
    )
    parser.add_argument(
        "--add-pval-fields",
        action="store_true",
        help=(
            "Append pragmatic v1 score, Firth-status, tail, and ranking fields. "
            "Fit shards also include score null statistics for later empirical score calibration."
        ),
    )
    parser.add_argument(
        "--pval-adds-batch-size",
        type=int,
        default=20000,
        help="Feature rows per batch when adding observed score-test fields",
    )


def _add_solver_input_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--gene-tree-glob",
        help="Glob for *_tree.txt files used to rebuild predictors for solver-permutation calibration",
    )
    group.add_argument(
        "--gene-tree-list",
        help="Text file listing gene tree paths for solver-permutation calibration",
    )
    group.add_argument(
        "--count-matrix",
        help="Gene-family-by-species count matrix for solver-permutation calibration",
    )
    group.add_argument(
        "--feature-matrix",
        help="Normalized feature-by-species matrix for solver-permutation calibration",
    )
    parser.add_argument(
        "--count-matrix-sep", default=None, help="Field separator for --count-matrix"
    )
    parser.add_argument(
        "--feature-matrix-sep",
        default="\t",
        help="Field separator for --feature-matrix",
    )
    parser.add_argument(
        "--feature-metadata",
        default=None,
        help="Optional feature metadata TSV for --feature-matrix",
    )
    parser.add_argument(
        "--feature-matrix-read-chunksize",
        type=int,
        default=20000,
        help="Rows per pandas chunk when streaming --feature-matrix predictors",
    )
    parser.add_argument(
        "--matrix-cache",
        default=None,
        help="Optional Parquet matrix cache directory for solver-permutation predictors",
    )
    parser.add_argument(
        "--matrix-read-batch-size",
        type=int,
        default=20000,
        help="Rows per batch when streaming text matrices or reading matrix caches",
    )
    parser.add_argument(
        "--matrix-cache-layout",
        choices=["dense", "sparse"],
        default="dense",
        help="Matrix cache layout expected when a cache is built by an upstream step",
    )


def _add_solver_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=0.25,
        help="Solver ridge penalty for solver-permutation calibration",
    )
    parser.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
        help=(
            "Solver backend for solver-permutation calibration. "
            "reverse_score/pc_score calibrate the fast trait-as-response score screen."
        ),
    )
    parser.add_argument(
        "--max-pql-dim",
        type=int,
        default=512,
        help="Maximum dense PQL parameter dimension before auto uses scalable PC/ridge",
    )
    parser.add_argument("--pql-iterations", type=int, default=3)
    parser.add_argument("--solver-maxiter", type=int, default=1000)
    parser.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
        help="When to run Bernoulli Firth refits for exact PQL calibration fits",
    )
    parser.add_argument("--firth-max-iter", type=int, default=25)
    parser.add_argument("--firth-tol", type=float, default=1e-5)
    parser.add_argument(
        "--rho-blend",
        type=float,
        default=0.0,
        help="Solver rho_blend for solver-permutation calibration",
    )
    parser.add_argument(
        "--auto-rho",
        action="store_true",
        help="Auto-tune rho_blend to achieve target n_eff; reads from --solver-meta if available, otherwise computes from prep phylo_cov",
    )
    parser.add_argument(
        "--solver-meta",
        default="solver_meta.json",
        help="Path to solver_meta.json written by run_ridge_solver.py (used by --auto-rho to match rho)",
    )
    parser.add_argument(
        "--neff-threshold",
        type=float,
        default=15.0,
        help="Solver n_eff threshold for solver-permutation calibration",
    )
    parser.add_argument(
        "--pad-length",
        type=int,
        default=0,
        help="Optional pad length for solver-permutation calibration",
    )
    parser.add_argument(
        "--bridge-scale",
        type=float,
        default=5.0,
        help="Bridge-weight scale for solver-permutation calibration",
    )
    parser.add_argument(
        "--bridge-r2-disable",
        type=float,
        default=0.95,
        help="Bridge-weight disable threshold for solver-permutation calibration",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate deterministic ridge outputs")
    _add_core_args(parser)
    _add_parametric_null_args(parser)
    _add_solver_null_task_args(parser)
    _add_solver_null_config_args(parser)
    _add_solver_input_args(parser)
    _add_solver_backend_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-prefix", default="calibrated")
    return parser
