#!/usr/bin/env python3
"""One-command pipeline: prepare → solve → calibrate → QQ plots.

Wraps the individual scripts with recommended defaults so a typical run is:

    pixi run pipeline \
      --species-list species.txt \
      --cov-matrix covariance.txt \
      --phenotype-file traits.tsv \
      --phenotype-columns Eusocial Sociality \
      --species-tree SpeciesTree.tre \
      --gene-tree-glob 'data/OG*_tree.txt' \
      --outdir runs/my_analysis

For each phenotype this runs:
  1. prepare_data.py   → {outdir}/{trait}/prep.npz
  2. run_ridge_solver.py → {outdir}/{trait}/genome_wide_stats.csv
  3. calibrate.py      → {outdir}/{trait}/calibrated_*
  4. qq_plots           → {outdir}/{trait}/qq/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd: list[str], label: str) -> None:
    """Run a subprocess, stream output, and raise on failure."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  $ {' '.join(cmd)}\n")
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\nFAILED ({elapsed:.0f}s): {label}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"  Done ({elapsed:.0f}s)")


def _append_gene_source(cmd: list[str], args: argparse.Namespace) -> list[str]:
    """Append the selected gene source arguments to a command."""

    if args.count_matrix:
        cmd += ["--count-matrix", args.count_matrix]
        if args.count_matrix_sep:
            cmd += ["--count-matrix-sep", args.count_matrix_sep]
    elif args.gene_tree_list:
        cmd += ["--gene-tree-list", args.gene_tree_list]
    else:
        cmd += ["--gene-tree-glob", args.gene_tree_glob]
    return cmd


def build_prepare_command(
    args: argparse.Namespace, trait: str, prep_prefix: str
) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/prepare_data.py",
        "--species-list",
        args.species_list,
        "--cov-matrix",
        args.cov_matrix,
        "--phenotype-file",
        args.phenotype_file,
        "--phenotype-column",
        trait,
        "--out-prefix",
        prep_prefix,
    ]
    if args.busco_column:
        cmd += ["--busco-column", args.busco_column]
    if args.covariate_columns:
        cmd += ["--covariate-columns", *args.covariate_columns]
    return cmd


def build_solver_command(
    args: argparse.Namespace, prep_prefix: str, stats_csv: str, solver_meta: str
) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/run_ridge_solver.py",
        "--prep-npz",
        prep_prefix + ".npz",
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--auto-rho",
        "--out-csv",
        stats_csv,
        "--out-format",
        "both",
        "--out-meta",
        solver_meta,
    ]
    return _append_gene_source(cmd, args)


def build_calibrate_command(
    args: argparse.Namespace,
    prep_prefix: str,
    stats_csv: str,
    solver_meta: str,
    cal_prefix: str,
) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/calibrate.py",
        "--genome-wide",
        stats_csv,
        "--prep-npz",
        prep_prefix + ".npz",
        "--calibration-backend",
        "solver_permutation",
        "--auto-rho",
        "--solver-meta",
        solver_meta,
        "--solver-null-ogs",
        str(args.solver_null_ogs),
        "--solver-null-perms",
        str(args.solver_null_perms),
        "--solver-null-scheme",
        args.solver_null_scheme,
        "--solver-null-binning",
        args.solver_null_binning,
        "--solver-null-min-pool",
        str(args.solver_null_min_pool),
        "--solver-presence-bins",
        str(args.solver_presence_bins),
        "--solver-copy-bins",
        str(args.solver_copy_bins),
        "--solver-reps-per-bin",
        str(args.solver_reps_per_bin),
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--seed",
        str(args.seed),
        "--top-n",
        str(args.top_n),
        "--out-prefix",
        cal_prefix,
    ]
    _append_gene_source(cmd, args)
    if args.species_tree and args.solver_null_scheme in {"clade", "fixed_trait_clade"}:
        cmd += ["--species-tree", args.species_tree]
    return cmd


def build_qq_command(cal_prefix: str, qq_dir: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "orthoglmm.qq_plots",
        "--summary_csv",
        cal_prefix + "_genome_wide_stats.csv",
        "--outdir",
        qq_dir,
    ]


def run_one_trait(args: argparse.Namespace, trait: str) -> Path:
    """Run the full pipeline for a single phenotype column."""
    trait_dir = Path(args.outdir) / trait
    trait_dir.mkdir(parents=True, exist_ok=True)

    prep_prefix = str(trait_dir / "prep")
    stats_csv = str(trait_dir / "genome_wide_stats.csv")
    solver_meta = str(trait_dir / "solver_meta.json")
    cal_prefix = str(trait_dir / "calibrated")

    # ── Step 1: Prepare ──────────────────────────────────────────
    cmd = build_prepare_command(args, trait, prep_prefix)
    _run(cmd, f"[{trait}] Step 1/4: Prepare data")

    # ── Step 2: Solve ────────────────────────────────────────────
    cmd = build_solver_command(args, prep_prefix, stats_csv, solver_meta)
    _run(cmd, f"[{trait}] Step 2/4: Ridge solver")

    # ── Step 3: Calibrate ────────────────────────────────────────
    cmd = build_calibrate_command(args, prep_prefix, stats_csv, solver_meta, cal_prefix)
    _run(cmd, f"[{trait}] Step 3/4: Calibrate (solver-permutation)")

    # ── Step 4: QQ plots ─────────────────────────────────────────
    qq_dir = str(trait_dir / "qq")
    cmd = build_qq_command(cal_prefix, qq_dir)
    _run(cmd, f"[{trait}] Step 4/4: QQ plots")

    print(f"\n  Results for '{trait}' in: {trait_dir}/")
    return trait_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the full OrthoGLMM deterministic pipeline (prepare → solve → calibrate → QQ)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  # Single phenotype, gene trees:
  pixi run pipeline \\
    --species-list species.txt --cov-matrix cov.txt \\
    --phenotype-file traits.tsv --phenotype-columns Eusocial \\
    --species-tree SpeciesTree.tre \\
    --gene-tree-glob 'data/OG*_tree.txt'

  # Multiple phenotypes, count matrix:
  pixi run pipeline \\
    --species-list species.txt --cov-matrix cov.txt \\
    --phenotype-file traits.tsv --phenotype-columns Eusocial Sociality BodyMass \\
    --species-tree SpeciesTree.tre \\
    --count-matrix gene_counts.tsv \\
    --outdir runs/multi_trait

  # With covariates and production clade-block calibration:
  pixi run pipeline \\
    --species-list species.txt --cov-matrix cov.txt \\
    --phenotype-file traits.tsv --phenotype-columns Eusocial \\
    --gene-tree-glob 'data/OG*_tree.txt' \\
    --covariate-columns GC --busco-column BUSCO \\
    --solver-null-scheme fixed_trait_clade --species-tree species.tre
""",
    )

    # ── Required inputs ──────────────────────────────────────────
    req = p.add_argument_group("required inputs")
    req.add_argument(
        "--species-list",
        required=True,
        help="Text file with species names (one per line)",
    )
    req.add_argument(
        "--cov-matrix", required=True, help="Phylogenetic covariance matrix file"
    )
    req.add_argument(
        "--phenotype-file",
        required=True,
        help="TSV/CSV with phenotype and covariate columns",
    )
    req.add_argument(
        "--phenotype-columns",
        required=True,
        nargs="+",
        help="One or more phenotype column names to analyze (each runs independently)",
    )

    # ── Gene data (at least one required) ────────────────────────
    genes = p.add_argument_group("gene data (pick one)")
    gene_src = genes.add_mutually_exclusive_group(required=True)
    gene_src.add_argument(
        "--gene-tree-glob",
        help="Glob pattern for gene tree files (e.g. 'data/OG*_tree.txt')",
    )
    gene_src.add_argument(
        "--gene-tree-list", help="Text file with gene tree paths, one per line"
    )
    gene_src.add_argument(
        "--count-matrix", help="Gene-family-by-species count matrix (first col = IDs)"
    )
    genes.add_argument(
        "--count-matrix-sep",
        default=None,
        help="Field separator for count matrix (default: auto-detect)",
    )

    # ── Optional inputs ──────────────────────────────────────────
    opt = p.add_argument_group("optional inputs")
    opt.add_argument(
        "--covariate-columns",
        nargs="*",
        default=None,
        help="Extra covariate columns from phenotype file (e.g. GC BUSCO)",
    )
    opt.add_argument(
        "--busco-column", default=None, help="BUSCO completeness column name"
    )
    opt.add_argument(
        "--species-tree",
        default=None,
        help="Species tree (Newick) for clade-block calibration",
    )

    # ── Solver tuning ────────────────────────────────────────────
    solver = p.add_argument_group("solver tuning")
    solver.add_argument(
        "--ridge-lambda",
        type=float,
        default=0.05,
        help="L2 penalty on fixed effects (default: 0.05)",
    )
    solver.add_argument(
        "--neff-threshold",
        type=float,
        default=15.0,
        help="Effective sample size threshold for PC fallback (default: 15)",
    )

    # ── Calibration tuning ───────────────────────────────────────
    cal = p.add_argument_group("calibration tuning")
    cal.add_argument(
        "--solver-null-ogs",
        type=int,
        default=400,
        help="Number of orthogroups for null pool (default: 400)",
    )
    cal.add_argument(
        "--solver-null-perms",
        type=int,
        default=200,
        help="Permutations per null orthogroup (default: 200)",
    )
    cal.add_argument(
        "--solver-null-scheme",
        choices=[
            "iid",
            "clade",
            "fixed_trait_clade",
            "phylo_matched",
            "liability",
            "rank_match",
        ],
        default="fixed_trait_clade",
        help="Solver null scheme (default: fixed_trait_clade; clade/fixed_trait_clade require --species-tree)",
    )
    cal.add_argument(
        "--solver-null-binning",
        choices=["auto", "global", "matched", "hybrid"],
        default="hybrid",
        help=(
            "Null pooling strategy (default: hybrid; matched presence/absence "
            "and global copy-number)"
        ),
    )
    cal.add_argument(
        "--solver-null-min-pool",
        type=int,
        default=10,
        help="Min null z-scores for isotonic fit (default: 10)",
    )
    cal.add_argument(
        "--solver-presence-bins",
        type=int,
        default=20,
        help="Prevalence bins for matched presence calibration (default: 20)",
    )
    cal.add_argument(
        "--solver-copy-bins",
        type=int,
        default=3,
        help="Copy-number mean/zero-fraction bins per axis (default: 3)",
    )
    cal.add_argument(
        "--solver-reps-per-bin",
        type=int,
        default=3,
        help="Representatives per non-empty calibration bin (default: 3)",
    )
    cal.add_argument(
        "--top-n",
        type=int,
        default=2000,
        help="Number of top candidates to report (default: 2000)",
    )
    cal.add_argument(
        "--seed", type=int, default=42, help="Random seed for calibration (default: 42)"
    )

    # ── Output ───────────────────────────────────────────────────
    out = p.add_argument_group("output")
    out.add_argument(
        "--outdir", default="runs", help="Output directory (default: runs/)"
    )

    return p


def validate_pipeline_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Validate cross-argument requirements not expressible in argparse groups."""

    if (
        args.solver_null_scheme in {"clade", "fixed_trait_clade"}
        and not args.species_tree
    ):
        parser.error(
            f"--species-tree is required when using --solver-null-scheme {args.solver_null_scheme}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_pipeline_args(args, parser)

    print(f"OrthoGLMM Pipeline")
    print(f"  Phenotypes: {', '.join(args.phenotype_columns)}")
    print(f"  Output:     {args.outdir}/")

    t_total = time.time()
    results = {}
    for trait in args.phenotype_columns:
        trait_dir = run_one_trait(args, trait)
        results[trait] = trait_dir

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  Pipeline complete ({elapsed:.0f}s)")
    print(f"{'='*60}")
    for trait, d in results.items():
        print(f"  {trait}:")
        print(f"    Stats:      {d}/calibrated_genome_wide_stats.csv")
        print(f"    Top hits:   {d}/calibrated_top_candidates.csv")
        print(f"    QQ plots:   {d}/qq/")
        print(f"    Calibrator: {d}/calibrated_calibrator.json")


if __name__ == "__main__":
    main()
