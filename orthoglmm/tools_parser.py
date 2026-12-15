"""Argument parser construction for the consolidated OrthoGLMM CLI."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import Any


def build_parser(commands: Any) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="OrthoGLMM command line tools.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Common workflows:
              orthoglmm smoke
                  Run the tiny packaged workflow check.

              orthoglmm pipeline --write-config-template run.toml
              orthoglmm pipeline --config run.toml --dry-run
              orthoglmm pipeline --config run.toml
                  Configure, preview, and run the deterministic pipeline.

              orthoglmm make-tasks --task-output-dir RUN/og/tasks -- ...
              orthoglmm run-tasks --task-manifest RUN/og/tasks/manifest.json
              orthoglmm merge-null --task-manifest RUN/og/tasks/manifest.json --out RUN/og/merged_nulls.parquet
              orthoglmm apply-null --task-manifest RUN/og/tasks/manifest.json --null-input RUN/og/merged_nulls.parquet
                  Chunk solver-null calibration for SLURM, Nextflow, or local workers.
            """
        ).strip(),
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"orthoglmm {commands._orthoglmm_version()}",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    shortlist = sub.add_parser("shortlist", help="Write exploratory feature and family rankings")
    shortlist.add_argument("--results", required=True)
    shortlist.add_argument("--outdir", required=True)
    shortlist.add_argument("--prep-npz")
    shortlist.add_argument("--feature-matrix")
    shortlist.add_argument("--feature-matrix-sep", default="\t")
    shortlist.set_defaults(func=commands.cmd_shortlist)

    p_version = sub.add_parser(
        "version", help="Report OrthoGLMM version and git state."
    )
    p_version.set_defaults(func=commands.cmd_version)

    p_pipeline = sub.add_parser(
        "pipeline",
        add_help=False,
        help="Run the full deterministic pipeline from CLI flags or TOML config.",
    )
    p_pipeline.add_argument("pipeline_args", nargs=argparse.REMAINDER)
    p_pipeline.set_defaults(func=commands.cmd_pipeline)

    p_doctor = sub.add_parser(
        "doctor", help="Check local environment and TOML/YAML/JSON run configs."
    )
    p_doctor.add_argument("--pipeline-config", default=None)
    p_doctor.add_argument("--sequence-config", default=None)
    p_doctor.add_argument("--node-config", default=None)
    p_doctor.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings such as missing optional external commands as failures.",
    )
    p_doctor.set_defaults(func=commands.cmd_doctor)

    p_smoke = sub.add_parser(
        "smoke",
        help="Run the tiny V1 end-to-end workflow check.",
        description=(
            "Run prepare -> solver -> packed solver-null fit -> apply -> summarize "
            "against examples/v1_tiny_orthofinder."
        ),
    )
    p_smoke.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Defaults to a temporary "
            "/tmp/orthoglmm_v1_smoke_* directory."
        ),
    )
    p_smoke.add_argument(
        "--example-dir",
        default=None,
        help=(
            "Tiny example directory. Defaults to source-checkout examples or "
            "installed package data."
        ),
    )
    p_smoke.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete --output-dir before running when it already exists.",
    )
    p_smoke.add_argument(
        "--solver-null-ogs",
        type=int,
        default=4,
        help="Representative features for the tiny null pool (default: 4).",
    )
    p_smoke.add_argument(
        "--solver-null-perms",
        type=int,
        default=4,
        help="Permutations per representative for the tiny null pool (default: 4).",
    )
    p_smoke.set_defaults(func=commands.cmd_smoke)

    p_eval = sub.add_parser(
        "evaluate-null", help="Evaluate uniformity of null-suite p-values"
    )
    p_eval.add_argument("--summary", type=Path, required=True)
    p_eval.add_argument(
        "--columns", nargs="*", default=["presence_empirical", "copynumber_empirical"]
    )
    p_eval.add_argument("--bins", type=int, default=10)
    p_eval.add_argument("--alpha", type=float, default=0.05)
    p_eval.set_defaults(func=commands.cmd_evaluate_null)

    p_cal = sub.add_parser(
        "build-calibrator", help="Build isotonic z_beta->p calibrator from null JSONs"
    )
    p_cal.add_argument("--null-dir", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, required=True)
    p_cal.set_defaults(func=commands.cmd_build_calibrator)

    p_sum = sub.add_parser("summarize-og", help="Summarize a single OG JSON result")
    p_sum.add_argument("json_file")
    p_sum.add_argument("--alpha", type=float, default=0.05)
    p_sum.add_argument("--emp-alpha", type=float, default=0.1)
    p_sum.add_argument("--metrics_csv", type=str, default=None)
    p_sum.add_argument("--markdown", action="store_true")
    p_sum.set_defaults(func=commands.cmd_summarize_og)

    p_pfam = sub.add_parser(
        "annotate-pfam",
        help="Append Pfam/HMMER domain summaries to OrthoGLMM result CSVs.",
    )
    p_pfam.add_argument(
        "--results",
        required=True,
        help="Result CSV or directory of result CSVs with feature_id or orthogroup_id columns.",
    )
    p_pfam.add_argument(
        "--orthofinder",
        required=True,
        help="OrthoFinder Results_* directory containing Orthogroups/HOG tables.",
    )
    p_pfam.add_argument(
        "--pfam-domtblout",
        required=True,
        help="HMMER hmmscan --domtblout file, preferably generated with --cut_ga.",
    )
    p_pfam.add_argument(
        "--pfam-hmm-dat",
        required=True,
        help="Pfam-A.hmm.dat metadata file for names/descriptions/accessions.",
    )
    p_pfam.add_argument("--out", required=True, help="Output directory.")
    p_pfam.set_defaults(func=commands.cmd_annotate_pfam)

    p_reps = sub.add_parser(
        "make-og-reps",
        help="Select OrthoFinder OG representative proteins for meta-family links.",
    )
    p_reps.add_argument("--orthofinder", required=True)
    p_reps.add_argument("--proteins", required=True)
    p_reps.add_argument("--out", required=True)
    p_reps.add_argument("--small-og-threshold", type=int, default=20)
    p_reps.add_argument("--large-representatives", type=int, default=5)
    p_reps.add_argument("--min-length", type=int, default=30)
    p_reps.set_defaults(func=commands.cmd_make_og_reps)

    p_links = sub.add_parser(
        "build-og-links",
        help="Build similarity-derived OG-OG links from representative proteins.",
    )
    p_links.add_argument("--og-reps", required=True)
    p_links.add_argument("--engine", choices=["mmseqs2"], default="mmseqs2")
    p_links.add_argument("--out", required=True)
    p_links.add_argument("--mmseqs-bin", default="mmseqs")
    p_links.add_argument("--tmp-dir", default=None)
    p_links.add_argument("--evalue", type=float, default=1e-5)
    p_links.add_argument("--bitscore", type=float, default=50.0)
    p_links.add_argument("--query-coverage", type=float, default=0.4)
    p_links.add_argument("--target-coverage", type=float, default=0.4)
    p_links.set_defaults(func=commands.cmd_build_og_links)

    p_cluster = sub.add_parser(
        "cluster-og-links",
        help="Cluster OG-OG similarity links into meta-families with MCL.",
    )
    p_cluster.add_argument("--links", required=True)
    p_cluster.add_argument("--engine", choices=["mcl"], default="mcl")
    p_cluster.add_argument("--out", required=True)
    p_cluster.add_argument("--mcl-bin", default="mcl")
    p_cluster.add_argument("--inflation", type=float, default=2.0)
    p_cluster.add_argument("--include-singletons", action="store_true")
    p_cluster.add_argument("--tmp-dir", default=None)
    p_cluster.set_defaults(func=commands.cmd_cluster_og_links)

    p_meta = sub.add_parser(
        "make-meta-features",
        help="Build meta-family feature matrices from clustered OG links.",
    )
    p_meta.add_argument("--orthofinder", required=True)
    p_meta.add_argument("--meta-families", required=True)
    p_meta.add_argument("--out", required=True)
    p_meta.add_argument("--pfam-feature-summary", default=None)
    p_meta.add_argument("--count-matrix", default=None)
    p_meta.add_argument("--count-matrix-cache", default=None)
    p_meta.add_argument("--count-matrix-sep", default="\t")
    p_meta.add_argument("--matrix-read-batch-size", type=int, default=20000)
    p_meta.set_defaults(func=commands.cmd_make_meta_features)

    p_scan = sub.add_parser(
        "scan",
        help="Run the deterministic solver on an existing feature matrix.",
    )
    p_scan.add_argument("--prep-npz", required=True)
    p_scan.add_argument("--feature-matrix", required=True)
    p_scan.add_argument("--feature-matrix-sep", default="\t")
    p_scan.add_argument("--feature-metadata", default=None)
    p_scan.add_argument("--feature-type", default=None)
    p_scan.add_argument("--feature-matrix-read-chunksize", type=int, default=20000)
    p_scan.add_argument("--matrix-cache", default=None)
    p_scan.add_argument("--build-matrix-cache", action="store_true")
    p_scan.add_argument("--matrix-read-batch-size", type=int, default=20000)
    p_scan.add_argument(
        "--matrix-cache-layout", choices=["dense", "sparse"], default="dense"
    )
    p_scan.add_argument("--ridge-lambda", type=float, default=0.25)
    p_scan.add_argument("--neff-threshold", type=float, default=15.0)
    p_scan.add_argument("--rho-blend", type=float, default=0.0)
    p_scan.add_argument("--auto-rho", action="store_true")
    p_scan.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
    )
    p_scan.add_argument("--max-pql-dim", type=int, default=512)
    p_scan.add_argument("--screen-batch-size", type=int, default=200)
    p_scan.add_argument("--pql-iterations", type=int, default=3)
    p_scan.add_argument("--solver-maxiter", type=int, default=1000)
    p_scan.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
    )
    p_scan.add_argument("--firth-max-iter", type=int, default=25)
    p_scan.add_argument("--firth-tol", type=float, default=1e-5)
    p_scan.add_argument("--pad-length", type=int, default=0)
    p_scan.add_argument("--chunk-index", type=int, default=0)
    p_scan.add_argument("--n-chunks", type=int, default=1)
    p_scan.add_argument("--checkpoint-every", type=int, default=500)
    p_scan.add_argument("--checkpoint-path", default=None)
    p_scan.add_argument("--resume", action="store_true")
    p_scan.add_argument(
        "--out-format", choices=["csv", "parquet", "both"], default="csv"
    )
    p_scan.add_argument("--out-csv", required=True)
    p_scan.add_argument("--out-meta", required=True)
    p_scan.add_argument("--dry-run", action="store_true")
    p_scan.set_defaults(func=commands.cmd_scan)

    p_make = sub.add_parser(
        "make-tasks",
        help="Create a solver-null calibration task manifest without running null fits.",
    )
    p_make.add_argument("--task-output-dir", required=True)
    p_make.add_argument("calibrate_args", nargs=argparse.REMAINDER)
    p_make.set_defaults(func=commands.cmd_make_tasks)

    p_run = sub.add_parser(
        "run-tasks",
        help="Run solver-null fit chunks described by a task manifest.",
    )
    p_run.add_argument("--task-manifest", required=True)
    p_run.add_argument("--chunk-indices", default=None)
    p_run.add_argument("--workers", type=int, default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=commands.cmd_run_tasks)

    p_merge = sub.add_parser(
        "merge-null",
        help="Validate and merge solver-null chunks from a task manifest.",
    )
    p_merge.add_argument("--task-manifest", required=True)
    p_merge.add_argument("--out", required=True)
    p_merge.set_defaults(func=commands.cmd_merge_null)

    p_apply = sub.add_parser(
        "apply-null",
        help="Apply solver-null chunks from a task manifest to observed results.",
    )
    p_apply.add_argument("--task-manifest", required=True)
    p_apply.add_argument("--out-prefix", default=None)
    p_apply.add_argument("--null-input", action="append", default=None)
    p_apply.add_argument("--dry-run", action="store_true")
    p_apply.set_defaults(func=commands.cmd_apply_null)

    p_adapt = sub.add_parser(
        "plan-adaptive-nulls",
        help="Plan additional solver-null depth for under-resolved calibrated pools.",
    )
    p_adapt.add_argument("--results", required=True)
    p_adapt.add_argument("--task-manifest", required=True)
    p_adapt.add_argument("--task-output-dir", required=True)
    p_adapt.add_argument("--target-fdr", type=float, default=0.05)
    p_adapt.add_argument("--target-resolved-hits", type=int, default=1000)
    p_adapt.add_argument("--max-null-pool-size", type=int, default=50000)
    p_adapt.add_argument("--safety-margin", type=float, default=0.05)
    p_adapt.add_argument("--raw-rank-col", default="auto")
    p_adapt.add_argument("--seed-offset", type=int, default=1_000_003)
    p_adapt.set_defaults(func=commands.cmd_plan_adaptive_nulls)

    p_depth = sub.add_parser(
        "predict-null-depth",
        help="Project null draws needed to move empirical q-floors below targets.",
    )
    p_depth.add_argument(
        "--results",
        nargs="*",
        default=None,
        help="Calibrated result CSV/parquet tables or globs.",
    )
    p_depth.add_argument(
        "--target-q",
        type=float,
        nargs="+",
        default=[0.10, 0.05, 0.01],
        help="Target empirical q-floor values.",
    )
    p_depth.add_argument(
        "--reps-per-bin",
        type=int,
        default=10,
        help="Representative features per bin for converting null pool size to permutations.",
    )
    p_depth.add_argument(
        "--safety-margin",
        type=float,
        default=0.05,
        help="Fractional overshoot applied to recommended null depth (default: 0.05).",
    )
    p_depth.add_argument("--q-col", default="empirical_q")
    p_depth.add_argument("--p-col", default="empirical_p")
    p_depth.add_argument("--pool-col", default="calibration_null_pool_size")
    p_depth.add_argument("--test-col", default="test_mode")
    p_depth.add_argument("--bin-col", default="calibration_bin")
    p_depth.add_argument(
        "--current-q-floor",
        type=float,
        default=None,
        help="Manual mode: current minimum empirical q/floor.",
    )
    p_depth.add_argument(
        "--current-null-pool-size",
        type=int,
        default=None,
        help="Manual mode: current null pool size.",
    )
    p_depth.add_argument("--test-mode", default=None, help="Manual mode label.")
    p_depth.add_argument("--calibration-bin", default=None, help="Manual mode label.")
    p_depth.add_argument(
        "--out",
        default=None,
        help="Output CSV or parquet. Defaults to CSV on stdout.",
    )
    p_depth.set_defaults(func=commands.cmd_predict_null_depth)

    p_summary = sub.add_parser(
        "summarize",
        help="Summarize calibrated OrthoGLMM result tables and QC/provenance fields.",
    )
    p_summary.add_argument("--results", required=True)
    p_summary.add_argument("--out", required=True)
    p_summary.set_defaults(func=commands.cmd_summarize)

    p_merge_parquet = sub.add_parser(
        "merge-parquet",
        help="Merge Parquet shards emitted by solver or calibration commands.",
    )
    p_merge_parquet.add_argument(
        "inputs",
        nargs="+",
        help="Parquet files, directories, or globs to merge.",
    )
    p_merge_parquet.add_argument("--output", required=True, help="Destination Parquet file.")
    p_merge_parquet.add_argument(
        "--source-column",
        default=None,
        help="Optional column recording each row's source shard path.",
    )
    p_merge_parquet.add_argument(
        "--compression",
        default="snappy",
        help="Parquet compression codec (default: snappy).",
    )
    p_merge_parquet.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --output if it already exists.",
    )
    p_merge_parquet.set_defaults(func=commands.cmd_merge_parquet)

    # Node calibrator from pooled node_canary_null
    p_node = sub.add_parser(
        "build-node-calibrator",
        help="Build isotonic z_beta->p calibrator for node tests from pooled node_canary_null",
    )
    p_node.add_argument(
        "--json-glob",
        type=str,
        required=True,
        help="Glob of JSON result files containing node_canary_null",
    )
    p_node.add_argument("--out", type=Path, required=True)

    p_node.set_defaults(func=commands.cmd_build_node_calibrator)

    p_sweep = sub.add_parser(
        "tree-sweep-summary",
        help="Summarize concordance across multiple tree/covariance runs",
    )
    p_sweep.add_argument(
        "--stats",
        nargs="+",
        required=True,
        help="Stats CSVs from different trees/covariances",
    )
    p_sweep.add_argument(
        "--labels", nargs="*", default=None, help="Optional labels matching --stats"
    )
    p_sweep.add_argument("--id-col", default="orthogroup_id")
    p_sweep.add_argument(
        "--test-col",
        default=None,
        help="Override test column (default: auto-detect test_mode/test)",
    )
    p_sweep.add_argument(
        "--test",
        default=None,
        help="Filter to a specific test name (e.g., presence, copynumber)",
    )
    p_sweep.add_argument(
        "--z-col",
        default=None,
        help="Override z column (default: auto-detect z_beta/z_score/z)",
    )
    p_sweep.add_argument("--top-k", type=int, default=1000)
    p_sweep.add_argument("--out", default=None)
    p_sweep.set_defaults(func=commands.cmd_tree_sweep_summary)

    p_prep = sub.add_parser(
        "prep-tree",
        help="Alias, prune, and graft a species tree to match a species list",
    )
    p_prep.add_argument(
        "--species-list", required=True, help="Path to species list (one per line)."
    )
    p_prep.add_argument("--tree", required=True, help="Path to species tree (Newick).")
    p_prep.add_argument(
        "--out-tree", required=True, help="Output path for pruned/grafted tree."
    )
    p_prep.add_argument(
        "--out-species-list",
        required=True,
        help="Output path for updated species list.",
    )
    p_prep.add_argument(
        "--alias-map",
        default=None,
        help="CSV/TSV mapping file for alias -> canonical names.",
    )
    p_prep.add_argument(
        "--alias-cols", default=None, help="Mapping columns as 'alias,canonical'."
    )
    p_prep.add_argument(
        "--alias-casefold",
        action="store_true",
        help="Case-fold alias keys when matching.",
    )
    p_prep.add_argument(
        "--genus-map",
        default=None,
        help="Optional CSV/TSV mapping file for species -> genus.",
    )
    p_prep.add_argument(
        "--genus-cols", default=None, help="Genus map columns as 'species,genus'."
    )
    p_prep.add_argument(
        "--genus-casefold",
        action="store_true",
        help="Case-fold genus map keys when matching.",
    )
    p_prep.add_argument(
        "--genus-sep",
        default="_",
        help="Comma-separated genus separators (default: '_').",
    )
    p_prep.add_argument(
        "--prune-extras",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune tree tips not in species list.",
    )
    p_prep.add_argument(
        "--graft-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Graft missing species by genus match.",
    )
    p_prep.add_argument(
        "--graft-branch-length",
        type=float,
        default=None,
        help="Branch length for grafted tips (default: donor length or 1.0).",
    )
    p_prep.add_argument(
        "--donor-policy",
        choices=["first", "cycle"],
        default="cycle",
        help="Donor selection policy within genus.",
    )
    p_prep.add_argument(
        "--species-order",
        choices=["input", "tree"],
        default="input",
        help="Order of output species list.",
    )
    p_prep.add_argument(
        "--report", default=None, help="Optional report path (.csv or .json)."
    )
    p_prep.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any species remain missing after grafting.",
    )
    p_prep.set_defaults(func=commands.cmd_prep_tree)

    p_batch = sub.add_parser(
        "tree-batch-rename",
        help="Rename/prune tips across many trees using a mapping table",
    )
    p_batch.add_argument(
        "--tree-glob", default=None, help="Glob of tree paths to process."
    )
    p_batch.add_argument(
        "--tree-list", default=None, help="Text file with tree paths (one per line)."
    )
    p_batch.add_argument(
        "--alias-map",
        required=True,
        help="CSV/TSV mapping file for alias -> canonical names.",
    )
    p_batch.add_argument(
        "--alias-cols", default=None, help="Mapping columns as 'alias,canonical'."
    )
    p_batch.add_argument(
        "--alias-casefold",
        action="store_true",
        help="Case-fold alias keys when matching.",
    )
    p_batch.add_argument(
        "--species-list", default=None, help="Optional species list to prune tips."
    )
    p_batch.add_argument(
        "--out-dir", required=True, help="Output directory for renamed trees."
    )
    p_batch.add_argument(
        "--suffix", default="_renamed", help="Suffix to append before extension."
    )
    p_batch.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs."
    )
    p_batch.add_argument("--report", default=None, help="Optional CSV report path.")
    p_batch.set_defaults(func=commands.cmd_tree_batch_rename)

    p_sweep_run = sub.add_parser(
        "tree-sweep-run", help="Run deterministic sweeps across multiple species trees"
    )
    p_sweep_run.add_argument(
        "--trees", nargs="*", default=None, help="List of species trees (Newick)."
    )
    p_sweep_run.add_argument(
        "--tree-list", default=None, help="Text file of tree paths (one per line)."
    )
    p_sweep_run.add_argument(
        "--labels", nargs="*", default=None, help="Optional labels matching trees."
    )
    p_sweep_run.add_argument(
        "--out-dir", default="tree_sweep", help="Output directory root."
    )
    p_sweep_run.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow reusing existing per-tree directories.",
    )

    p_sweep_run.add_argument("--phenotype-file", required=True)
    p_sweep_run.add_argument("--phenotype-column", required=True)
    p_sweep_run.add_argument("--covariate-columns", nargs="*", default=None)
    p_sweep_run.add_argument("--busco-column", default=None)
    p_sweep_run.add_argument("--keep-missing", action="store_true")
    p_sweep_run.add_argument("--bridge-scale", type=float, default=5.0)
    p_sweep_run.add_argument("--bridge-r2-disable", type=float, default=0.95)
    p_sweep_run.add_argument("--pc-k", type=int, default=5)

    group = p_sweep_run.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--gene-tree-glob", default=None, help="Glob for *_tree.txt files."
    )
    group.add_argument(
        "--gene-tree-list",
        default=None,
        help="Text file with one gene tree path per line.",
    )
    group.add_argument(
        "--count-matrix", default=None, help="Gene-by-species count matrix."
    )
    p_sweep_run.add_argument("--count-matrix-sep", default=None)
    p_sweep_run.add_argument("--ridge-lambda", type=float, default=0.05)
    p_sweep_run.add_argument("--rho-blend", type=float, default=0.9)
    p_sweep_run.add_argument("--neff-threshold", type=float, default=15.0)
    p_sweep_run.add_argument("--pad-length", type=int, default=None)
    p_sweep_run.add_argument(
        "--out-format", choices=["csv", "parquet", "both"], default="csv"
    )

    p_sweep_run.add_argument(
        "--run-calibrate", action=argparse.BooleanOptionalAction, default=True
    )
    p_sweep_run.add_argument("--n-null", type=int, default=200000)
    p_sweep_run.add_argument("--top-n", type=int, default=2000)
    p_sweep_run.add_argument("--null-batch-size", type=int, default=10000)
    p_sweep_run.add_argument("--skip-null-parquet", action="store_true")
    p_sweep_run.add_argument(
        "--null-mode", choices=["pagel", "iid", "clade", "mix"], default="pagel"
    )
    p_sweep_run.add_argument("--null-mix", default=None)
    p_sweep_run.add_argument("--clade-blocks", type=int, default=16)
    p_sweep_run.add_argument("--clade-noise", type=float, default=0.1)
    p_sweep_run.add_argument("--seed", type=int, default=0)
    p_sweep_run.set_defaults(func=commands.cmd_tree_sweep_run)

    p_trait = sub.add_parser(
        "trait-evolution",
        help="Fit continuous-trait evolution models via R (geiger/phytools).",
    )
    p_trait.add_argument("--tree", required=True)
    p_trait.add_argument("--phenotype-csv", required=True)
    p_trait.add_argument("--species-column", default="Species")
    p_trait.add_argument("--trait-column", required=True)
    p_trait.add_argument("--out-csv", required=True)
    p_trait.add_argument("--out-json", default=None)
    p_trait.add_argument("--rscript", default=None)
    p_trait.set_defaults(func=commands.cmd_trait_evolution)

    p_resid = sub.add_parser(
        "residualize-trait", help="Residualize a trait against covariates (OLS or SMA)."
    )
    p_resid.add_argument("--input-csv", required=True)
    p_resid.add_argument("--trait-column", required=True)
    p_resid.add_argument("--covariate-columns", nargs="+", required=True)
    p_resid.add_argument("--method", choices=["ols", "sma"], default="ols")
    p_resid.add_argument("--log10-trait", action="store_true")
    p_resid.add_argument("--log10-covariates", action="store_true")
    p_resid.add_argument("--out-csv", required=True)
    p_resid.add_argument("--out-column", default=None)
    p_resid.set_defaults(func=commands.cmd_residualize_trait)

    p_nodescan = sub.add_parser(
        "node-scan", help="Run deterministic max-stat internal-node scans."
    )
    p_nodescan.add_argument("--config", default=None)
    p_nodescan.add_argument(
        "--write-config-template",
        default=None,
        help="Write a starter TOML/YAML config and exit. TOML is recommended.",
    )
    p_nodescan.add_argument(
        "--orthofinder-results",
        default=None,
        help="OrthoFinder Results_* directory; per-OG tree paths are discovered automatically.",
    )
    p_nodescan.add_argument(
        "--outdir",
        default=None,
        help="Output directory; fills a standard out-prefix for the selected node-null task.",
    )
    p_nodescan.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config after TOML/CLI merging and exit.",
    )
    p_nodescan.add_argument("--prep-npz", default=None)
    node_group = p_nodescan.add_mutually_exclusive_group(required=False)
    node_group.add_argument("--gene-tree-glob", default=None)
    node_group.add_argument("--gene-tree-list", default=None)
    p_nodescan.add_argument("--species-tree", default=None)
    p_nodescan.add_argument("--out-prefix", default=None)
    p_nodescan.add_argument("--node-null-perms", type=int, default=None)
    p_nodescan.add_argument("--min-clade-size", type=int, default=None)
    p_nodescan.add_argument("--min-out-size", type=int, default=None)
    p_nodescan.add_argument("--min-total-positives", type=int, default=None)
    p_nodescan.add_argument(
        "--node-prefilter-topk",
        type=int,
        default=None,
        help="Keep only the top-K nodes by cheap raw phenotype split score before full fits; 0 disables.",
    )
    p_nodescan.add_argument(
        "--node-prefilter-min-abs-score",
        type=float,
        default=None,
        help="Drop nodes below this cheap raw absolute split score before full fits.",
    )
    p_nodescan.add_argument(
        "--node-screen-backend", choices=["jax-ridge", "none"], default=None
    )
    p_nodescan.add_argument("--node-screen-topk", type=int, default=None)
    p_nodescan.add_argument("--node-screen-ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--node-screen-irls-steps", type=int, default=None)
    p_nodescan.add_argument(
        "--node-screen-pad-nodes",
        type=int,
        default=None,
        help="Pad node-screen columns to this count; 0 uses next power of two.",
    )
    p_nodescan.add_argument("--node-prune-similarity", type=float, default=None)
    p_nodescan.add_argument("--clade-blocks", type=int, default=None)
    p_nodescan.add_argument("--ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--focal-ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--neff-threshold", type=float, default=None)
    p_nodescan.add_argument("--rho-blend", type=float, default=None)
    p_nodescan.add_argument("--pad-length", type=int, default=None)
    p_nodescan.add_argument(
        "--node-solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge"],
        default=None,
        help="Backend for exact node membership fits; defaults to auto.",
    )
    p_nodescan.add_argument(
        "--node-use-firth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply Firth bias correction to Bernoulli node fits.",
    )
    p_nodescan.add_argument("--node-pql-iterations", type=int, default=None)
    p_nodescan.add_argument("--node-solver-maxiter", type=int, default=None)
    p_nodescan.add_argument("--node-max-pql-dim", type=int, default=None)
    p_nodescan.add_argument("--seed", type=int, default=None)
    p_nodescan.add_argument(
        "--run-stepwise", action=argparse.BooleanOptionalAction, default=None
    )
    p_nodescan.add_argument("--stepwise-alpha", type=float, default=None)
    p_nodescan.add_argument("--max-origins", type=int, default=None)
    p_nodescan.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes across orthogroups.",
    )
    p_nodescan.add_argument(
        "--worker-threads",
        type=int,
        default=None,
        help="CPU/JAX thread budget per node-scan worker process.",
    )
    p_nodescan.add_argument(
        "--node-null-task",
        choices=["full", "fit", "fit-nulls", "apply"],
        default=None,
    )
    p_nodescan.add_argument("--node-null-shard-index", type=int, default=None)
    p_nodescan.add_argument("--node-null-n-shards", type=int, default=None)
    p_nodescan.add_argument(
        "--observed-summary",
        default=None,
        help="Observed summary CSV for --node-null-task apply.",
    )
    p_nodescan.add_argument(
        "--node-null-input",
        action="append",
        default=None,
        help="Null shard CSV/glob for --node-null-task apply; may be repeated.",
    )
    p_nodescan.set_defaults(func=commands.cmd_node_scan)

    p_seq = sub.add_parser(
        "flag-sequence-targets", help="Flag OGs for sequence-evolution follow-up."
    )
    p_seq.add_argument("--config", default=None)
    p_seq.add_argument(
        "--write-config-template",
        default=None,
        help="Write a starter TOML/YAML config and exit. TOML is recommended.",
    )
    p_seq.add_argument(
        "--orthofinder-results",
        default=None,
        help="OrthoFinder Results_* directory; per-OG tree and sequence paths are discovered automatically.",
    )
    p_seq.add_argument(
        "--outdir",
        default=None,
        help="Output directory; fills standard audit, targets, and stem-clade CSV names.",
    )
    p_seq.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config after TOML/CLI merging and exit.",
    )
    p_seq.add_argument("--prep-npz", default=None)
    seq_group = p_seq.add_mutually_exclusive_group(required=False)
    seq_group.add_argument("--gene-tree-glob", default=None)
    seq_group.add_argument("--gene-tree-list", default=None)
    p_seq.add_argument(
        "--species-tree",
        default=None,
        help="Species tree Newick used to normalize terminal gene-tree branch lengths.",
    )
    p_seq.add_argument(
        "--orthogroup-sequences-dir",
        default=None,
        help="Directory of OrthoFinder-style per-OG protein FASTA files.",
    )
    p_seq.add_argument("--out-csv", default=None)
    p_seq.add_argument(
        "--targets-csv",
        default=None,
        help="Optional curated sequence-follow-up target CSV sorted by best sequence-signal FDR.",
    )
    p_seq.add_argument(
        "--stem-clades-csv",
        default=None,
        help="Optional per-clade stem RER diagnostic CSV.",
    )
    p_seq.add_argument(
        "--count-matrix",
        default=None,
        help="Optional raw count matrix for secondary constant-copy metadata.",
    )
    p_seq.add_argument(
        "--count-matrix-cache",
        default=None,
        help="Optional MatrixStore cache for raw count matrix row lookup.",
    )
    p_seq.add_argument("--count-matrix-sep", default=None)
    p_seq.add_argument("--matrix-read-batch-size", type=int, default=None)
    p_seq.add_argument("--min-prevalence", type=float, default=None)
    p_seq.add_argument("--length-sd-frac", type=float, default=None)
    p_seq.add_argument("--rer-epsilon", type=float, default=None)
    p_seq.add_argument(
        "--relaxed-max-copy",
        type=int,
        default=None,
        help="Allow near-single-copy OGs with at most this many collapsed genes per species; set to 1 for strict single-copy mode.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-species",
        type=int,
        default=None,
        help="Maximum number of species allowed to exceed one collapsed gene.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-fraction",
        type=float,
        default=None,
        help="Alternative fraction-based allowance for species exceeding one collapsed gene.",
    )
    copy_prefilter_group = p_seq.add_mutually_exclusive_group()
    copy_prefilter_group.add_argument(
        "--disable-count-copy-prefilter",
        action="store_true",
        default=None,
        help="Do not reject by raw count matrix copy number before parsing trees; useful when raw counts include isoforms/transcripts.",
    )
    copy_prefilter_group.add_argument(
        "--enable-count-copy-prefilter",
        action="store_false",
        dest="disable_count_copy_prefilter",
        help="Use the raw count matrix as a hard copy-number prefilter before parsing trees.",
    )
    p_seq.add_argument(
        "--strict-single-copy",
        action="store_true",
        help="Shortcut for strict 1:1 orthology: max copy 1, no multi-copy species, and raw count prefilter enabled when a count matrix is provided.",
    )
    p_seq.add_argument("--stem-min-clade-size", type=int, default=None)
    p_seq.add_argument("--stem-min-out-size", type=int, default=None)
    p_seq.add_argument("--stem-min-positive-count", type=int, default=None)
    p_seq.add_argument("--stem-min-positive-fraction", type=float, default=None)
    p_seq.add_argument(
        "--stem-null-perms",
        type=int,
        default=None,
        help="Optional unrestricted label-shuffle permutations for stem RER max-statistic p-values.",
    )
    p_seq.add_argument("--stem-seed", type=int, default=None)
    p_seq.add_argument("--prime-fdr-alpha", type=float, default=None)
    p_seq.add_argument("--weak-fdr-alpha", type=float, default=None)
    p_seq.set_defaults(func=commands.cmd_flag_sequence_targets)

    return p
