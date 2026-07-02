"""CLI parser construction for the ridge solver script."""

from __future__ import annotations

import argparse


def add_solver_output_arguments(
    parser: argparse.ArgumentParser,
    *,
    out_csv_default: str,
    out_meta_default: str,
    out_csv_help: str | None = None,
    out_meta_help: str | None = None,
) -> None:
    out_csv_kwargs = {"help": out_csv_help} if out_csv_help is not None else {}
    out_meta_kwargs = {"help": out_meta_help} if out_meta_help is not None else {}
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for standard solver outputs. When set with default "
            "--out-csv/--out-meta values, writes genome_wide_stats.*, "
            "solver_meta.json, solver_summary.json, and provenance here."
        ),
    )
    parser.add_argument("--out-csv", default=out_csv_default, **out_csv_kwargs)
    parser.add_argument(
        "--out-format",
        choices=["csv", "parquet", "both"],
        default="csv",
        help="Choose CSV, Parquet, or both for the genome-wide stats output",
    )
    parser.add_argument("--out-meta", default=out_meta_default, **out_meta_kwargs)
    parser.add_argument(
        "--out-summary",
        default=None,
        help="Optional solver summary JSON path (default: solver_summary.json next to --out-meta).",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the deterministic OrthoGLMM solver across gene trees or feature matrices"
    )
    p.add_argument("--prep-npz", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--gene-tree-glob", help="Glob for *_tree.txt files")
    group.add_argument(
        "--gene-tree-list", help="Text file listing gene tree paths (one per line)"
    )
    group.add_argument(
        "--count-matrix",
        help="Tabular gene-family-by-species counts (first column IDs, others species)",
    )
    group.add_argument(
        "--feature-matrix",
        help="Normalized feature-by-species count matrix with feature IDs in the first column",
    )
    group.add_argument(
        "--orthofinder-results",
        help="OrthoFinder Results_* directory; scans HOGs, duplications, and putative xenologs",
    )
    p.add_argument(
        "--count-matrix-sep",
        default=None,
        help="Field separator for --count-matrix (default: auto-detect)",
    )
    p.add_argument(
        "--feature-matrix-sep",
        default="\t",
        help="Field separator for --feature-matrix (default: tab)",
    )
    p.add_argument(
        "--feature-metadata",
        default=None,
        help="Optional metadata TSV for --feature-matrix",
    )
    p.add_argument(
        "--feature-type",
        default="orthogroup",
        help="Default feature_type used when metadata is absent",
    )
    p.add_argument(
        "--feature-matrix-read-chunksize",
        type=int,
        default=20000,
        help="Rows per pandas chunk when streaming --feature-matrix scans",
    )
    p.add_argument(
        "--matrix-cache",
        default=None,
        help="Optional Parquet matrix cache directory for --count-matrix/--feature-matrix",
    )
    p.add_argument(
        "--build-matrix-cache",
        action="store_true",
        help="Build/update --matrix-cache from the input matrix before scanning",
    )
    p.add_argument(
        "--matrix-read-batch-size",
        type=int,
        default=20000,
        help="Rows per batch when streaming text matrices or building matrix caches",
    )
    p.add_argument(
        "--matrix-cache-layout",
        choices=["dense", "sparse"],
        default="dense",
        help="Storage layout when building --matrix-cache",
    )
    p.add_argument(
        "--include-orthogroups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include flat OrthoFinder orthogroup count features",
    )
    p.add_argument(
        "--include-hogs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OrthoFinder HOG features when using --orthofinder-results",
    )
    p.add_argument(
        "--include-duplications",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include event-level and OG-level duplication features",
    )
    p.add_argument(
        "--include-xenologs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include putative xenolog burden features",
    )
    p.add_argument(
        "--hog-prune-similarity",
        type=float,
        default=0.95,
        help="Jaccard similarity threshold for phenotype-blind HOG pruning",
    )
    p.add_argument(
        "--hog-max-per-parent",
        type=int,
        default=0,
        help="Maximum HOG representatives per parent orthogroup after pruning (0=unlimited)",
    )
    p.add_argument(
        "--hog-levels",
        default="auto",
        help=(
            "HOG levels to scan: auto (first/root-level file), all, or "
            "comma-separated levels such as N1,N25"
        ),
    )
    p.add_argument("--ridge-lambda", type=float, default=0.25)
    p.add_argument("--neff-threshold", type=float, default=15.0)
    p.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
        help=(
            "Solver backend; auto uses exact PQL below --max-pql-dim and PC/ridge "
            "above it. reverse_score/pc_score use a fast trait-as-response tier-1 "
            "score screen."
        ),
    )
    p.add_argument(
        "--max-pql-dim",
        type=int,
        default=512,
        help="Maximum dense PQL parameter dimension before auto uses scalable PC/ridge",
    )
    p.add_argument(
        "--screen-batch-size",
        type=int,
        default=200,
        help="Feature rows per vectorized reverse_score/pc_score batch",
    )
    p.add_argument("--pql-iterations", type=int, default=3)
    p.add_argument("--solver-maxiter", type=int, default=1000)
    p.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
        help="When to run Bernoulli Firth refits for exact PQL fits",
    )
    p.add_argument("--firth-max-iter", type=int, default=25)
    p.add_argument("--firth-tol", type=float, default=1e-5)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument(
        "--auto-rho",
        action="store_true",
        help="Auto-tune rho_blend to the minimum value achieving target n_eff",
    )
    p.add_argument(
        "--pad-length",
        type=int,
        default=0,
        help="Pad inputs to this many species for JAX compilation (0=auto)",
    )
    p.add_argument(
        "--chunk-index",
        type=int,
        default=0,
        help="0-based chunk index for parallel array jobs (requires --n-chunks > 1)",
    )
    p.add_argument(
        "--n-chunks",
        type=int,
        default=1,
        help="Total number of chunks; split count-matrix rows evenly across chunks",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Write a checkpoint CSV every N rows (0=disable)",
    )
    p.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional explicit checkpoint CSV path; default writes under ./checkpoints/",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="If a checkpoint CSV exists, skip OGs already in it and continue",
    )
    add_solver_output_arguments(
        p,
        out_csv_default="genome_wide_stats.csv",
        out_meta_default="solver_meta.json",
    )
    return p
