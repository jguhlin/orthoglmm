"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.provenance import git_state
from orthoglmm.node_scan_cli import (
    NODE_SCAN_CONFIG_ARG_NAMES as _NODE_SCAN_CONFIG_ARG_NAMES,
    NODE_SCAN_CONTROL_ARGS as _NODE_SCAN_CONTROL_ARGS,
    NODE_SCAN_DEFAULTS as _NODE_SCAN_DEFAULTS,
    NODE_SCAN_RUN_ARG_NAMES as _NODE_SCAN_RUN_ARG_NAMES,
    apply_node_scan_outdir as _apply_node_scan_outdir,
    cmd_node_scan,
    discover_node_scan_orthofinder_paths as _discover_node_scan_orthofinder_paths,
    node_scan_config_from_args as _node_scan_config_from_args,
    node_scan_template as _node_scan_template,
    prepare_node_scan_args as _prepare_node_scan_args,
    resolved_node_scan_config as _resolved_node_scan_config,
    run_node_scan_for_task as _run_node_scan_for_task,
    validate_node_scan_args as _validate_node_scan_args,
)
from orthoglmm.sequence_triage_cli import (
    SEQUENCE_TRIAGE_ARG_NAMES as _SEQUENCE_TRIAGE_ARG_NAMES,
    SEQUENCE_TRIAGE_CONTROL_ARGS as _SEQUENCE_TRIAGE_CONTROL_ARGS,
    SEQUENCE_TRIAGE_DEFAULTS as _SEQUENCE_TRIAGE_DEFAULTS,
    SEQUENCE_TRIAGE_REQUIRED_ARGS as _SEQUENCE_TRIAGE_REQUIRED_ARGS,
    apply_sequence_triage_outdir as _apply_sequence_triage_outdir,
    cmd_flag_sequence_targets,
    discover_sequence_triage_orthofinder_paths as _discover_sequence_triage_orthofinder_paths,
    prepare_sequence_triage_args as _prepare_sequence_triage_args,
    resolved_sequence_triage_config as _resolved_sequence_triage_config,
    sequence_triage_kwargs as _sequence_triage_kwargs,
    sequence_triage_template as _sequence_triage_template,
)
from orthoglmm.tools_tree import (
    _apply_name_map,
    _ensure_unique_tree_labels,
    _infer_genus,
    _iter_tree_inputs,
    _iter_tree_paths,
    _load_mapping,
    _load_script_module,
    _load_sweep_table,
    _parse_cols,
    _read_species_list,
    _top_k_overlap,
    _tree_leaf_labels,
    _tree_sweep_calibration_args,
    _tree_sweep_paths,
    _tree_sweep_prep_args,
    _tree_sweep_solver_args,
    _validate_tree_sweep_run_args,
    cmd_prep_tree,
    cmd_tree_batch_rename,
    cmd_tree_sweep_run,
    cmd_tree_sweep_summary,
)
from orthoglmm.tools_null_depth import (
    _expand_table_inputs,
    _null_depth_manual_rows,
    _null_depth_perms,
    _null_depth_projection_fields,
    _null_depth_table_rows,
    _read_table_auto,
    _safe_numeric,
    _value_counts,
    cmd_predict_null_depth,
)
from orthoglmm.tools_calibration import (
    _build_node_calibrator_payload,
    _evaluate_null_columns,
    _extract_node_canary_zbeta,
    _format_uniform_summary,
    _summarize_bayes_column,
    _summarize_uniform_pvalues,
    cmd_build_calibrator,
    cmd_build_node_calibrator,
    cmd_evaluate_null,
)
from orthoglmm.tools_scan import (
    _append_truthy_arg,
    _append_value_arg,
    _extend_scan_matrix_argv,
    _extend_scan_resume_argv,
    _extend_scan_solver_argv,
    _load_run_ridge_solver_module,
    _scan_base_argv,
    _scan_feature_metadata_path,
    _scan_solver_argv,
    cmd_scan,
)
from orthoglmm.tools_trait import (
    _log10_safe,
    _prepare_residualization_inputs,
    _residualize_vectors,
    _trait_evolution_command,
    cmd_residualize_trait,
    cmd_trait_evolution,
)


# ---------------------------------- doctor ----------------------------------


def cmd_doctor(args: argparse.Namespace) -> None:
    from orthoglmm.tools_doctor import cmd_doctor as _cmd_doctor

    _cmd_doctor(args, command_finder=shutil.which)


# ------------------------------- summarize-og -------------------------------


def cmd_summarize_og(args: argparse.Namespace) -> None:
    try:
        import summarize_result as _sr
    except Exception as e:
        raise SystemExit(f"Could not import summarize_result.py from repo root: {e}")
    try:
        obj = json.loads(Path(args.json_file).read_text())
    except Exception as e:
        raise SystemExit(f"Failed to read JSON: {e}")
    txt = _sr.summarize(
        obj,
        alpha=args.alpha,
        emp_alpha=args.emp_alpha,
        markdown=args.markdown,
        metrics_csv=args.metrics_csv,
    )
    print(txt)


def cmd_annotate_pfam(args: argparse.Namespace) -> None:
    from orthoglmm.pfam_annotation import annotate_pfam_outputs

    outputs = annotate_pfam_outputs(
        results=args.results,
        orthofinder=args.orthofinder,
        pfam_domtblout=args.pfam_domtblout,
        pfam_hmm_dat=args.pfam_hmm_dat,
        out=args.out,
        argv=sys.argv,
    )
    for key, value in outputs.items():
        if isinstance(value, list):
            for item in value:
                print(f"Wrote Pfam {key}: {item}")
        else:
            print(f"Wrote Pfam {key}: {value}")


def cmd_make_og_reps(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import write_og_representatives

    outputs = write_og_representatives(
        orthofinder=args.orthofinder,
        proteins=args.proteins,
        out=args.out,
        small_og_threshold=args.small_og_threshold,
        large_representatives=args.large_representatives,
        min_length=args.min_length,
    )
    print(f"Wrote OG representatives: {outputs['fasta']}")
    print(f"Wrote representative metadata: {outputs['metadata']}")
    print(f"Wrote missing protein report: {outputs['missing']}")


def cmd_build_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mmseqs_build_links

    if args.engine != "mmseqs2":
        raise SystemExit(f"Unsupported OG-link engine: {args.engine}")
    out = run_mmseqs_build_links(
        og_reps=args.og_reps,
        out=args.out,
        mmseqs=args.mmseqs_bin,
        evalue_max=args.evalue,
        bitscore_min=args.bitscore,
        query_coverage_min=args.query_coverage,
        target_coverage_min=args.target_coverage,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG links: {out}")


def cmd_cluster_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mcl_cluster_links

    if args.engine != "mcl":
        raise SystemExit(f"Unsupported OG-link clustering engine: {args.engine}")
    out = run_mcl_cluster_links(
        links=args.links,
        out=args.out,
        mcl=args.mcl_bin,
        inflation=args.inflation,
        include_singletons=args.include_singletons,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG meta-families: {out}")


def cmd_make_meta_features(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import make_meta_feature_matrices

    outputs = make_meta_feature_matrices(
        orthofinder=args.orthofinder,
        meta_families=args.meta_families,
        out=args.out,
        pfam_feature_summary=args.pfam_feature_summary,
        count_matrix=args.count_matrix,
        count_matrix_cache=args.count_matrix_cache,
        count_matrix_sep=args.count_matrix_sep,
        matrix_read_batch_size=args.matrix_read_batch_size,
    )
    for key, value in outputs.items():
        print(f"Wrote {key}: {value}")


def _orthoglmm_version() -> str:
    try:
        from importlib.metadata import version

        return version("orthoglmm")
    except Exception:
        return "unknown"


def cmd_version(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    git = git_state(repo_root)
    print(f"orthoglmm { _orthoglmm_version() }")
    print(f"python {platform.python_version()}")
    if git.get("head"):
        dirty = " dirty" if git.get("dirty") else ""
        print(f"git {git.get('head')}{dirty}")


def cmd_make_tasks(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import write_solver_null_manifest

    outputs = write_solver_null_manifest(
        calibrate_args=args.calibrate_args,
        task_output_dir=args.task_output_dir,
    )
    print(f"Wrote task manifest: {outputs['manifest']}")
    print(f"Wrote task table: {outputs['task_table']}")


def cmd_run_tasks(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import read_manifest, run_manifest_fit

    manifest = read_manifest(args.task_manifest)
    selected = args.chunk_indices or ",".join(str(i) for i in manifest["chunk_indices"])
    if args.dry_run:
        paths = run_manifest_fit(
            manifest_path=args.task_manifest,
            chunk_indices=args.chunk_indices,
            workers=args.workers,
            resume=args.resume,
            dry_run=True,
        )
        print(
            "Dry run: would run solver-null fit "
            f"chunks={selected} workers={args.workers or manifest.get('solver_null_workers', 1)}"
        )
        for path in paths:
            print(f"  output: {path}")
        return
    paths = run_manifest_fit(
        manifest_path=args.task_manifest,
        chunk_indices=args.chunk_indices,
        workers=args.workers,
        resume=args.resume,
    )
    for path in paths:
        print(f"Wrote solver-null chunk: {path}")


def cmd_merge_null(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import merge_manifest_nulls

    out = merge_manifest_nulls(manifest_path=args.task_manifest, out=args.out)
    print(f"Wrote merged nulls: {out}")


def cmd_apply_null(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import (
        args_from_manifest,
        load_calibrate_module,
        manifest_chunk_paths,
        read_manifest,
    )

    manifest = read_manifest(args.task_manifest)
    cal = load_calibrate_module()
    cal_args = args_from_manifest(manifest)
    cal_args.solver_null_task = "apply"
    cal_args.solver_null_input = (
        list(args.null_input)
        if args.null_input
        else [str(path) for path in manifest_chunk_paths(manifest)]
    )
    if args.out_prefix:
        cal_args.out_prefix = args.out_prefix
    if args.dry_run:
        print(
            "Dry run: would apply solver-null shards "
            f"inputs={cal_args.solver_null_input} out_prefix={cal_args.out_prefix}"
        )
        return
    cal.main(cal_args)


def cmd_plan_adaptive_nulls(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import plan_adaptive_nulls

    outputs = plan_adaptive_nulls(
        results=args.results,
        task_manifest=args.task_manifest,
        task_output_dir=args.task_output_dir,
        target_fdr=args.target_fdr,
        target_resolved_hits=args.target_resolved_hits,
        max_null_pool_size=args.max_null_pool_size,
        safety_margin=args.safety_margin,
        raw_rank_col=args.raw_rank_col,
        seed_offset=args.seed_offset,
    )
    print(f"Wrote adaptive pool plan: {outputs['pool_plan']}")
    print(f"Wrote adaptive pool targets: {outputs['pool_targets']}")
    if outputs["manifest"] is None:
        print("No additional null tasks are required for the requested target.")
    else:
        print(f"Wrote adaptive task manifest: {outputs['manifest']}")
        print(f"Wrote adaptive task table: {outputs['task_table']}")


def cmd_summarize(args: argparse.Namespace) -> None:
    df = _read_table_auto(args.results)
    summary: dict[str, object] = {
        "results": str(args.results),
        "row_count": int(len(df)),
        "columns": list(df.columns),
    }
    for col in ["test_mode", "calibration_status", "convergence_status"]:
        if col in df.columns:
            summary[f"{col}_counts"] = _value_counts(df[col])
    for col in ["empirical_p", "empirical_q", "p_val_calibrated", "fdr"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = {
                "finite": int(np.isfinite(vals).sum()),
                "min": float(np.nanmin(vals)) if np.isfinite(vals).any() else None,
                "max": float(np.nanmax(vals)) if np.isfinite(vals).any() else None,
            }
    for col in ["calibration_null_pool_size", "n_null_replicates"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = {
                "min": int(np.nanmin(vals)) if np.isfinite(vals).any() else None,
                "max": int(np.nanmax(vals)) if np.isfinite(vals).any() else None,
            }
    hash_cols = [
        col
        for col in [
            "settings_hash",
            "task_manifest_hash",
            "tree_hash",
            "trait_hash",
            "covariate_hash",
            "feature_matrix_hash",
        ]
        if col in df.columns
    ]
    summary["hash_columns"] = {
        col: sorted(str(x) for x in df[col].dropna().unique()) for col in hash_cols
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote summary: {out}")


def build_parser() -> argparse.ArgumentParser:
    from orthoglmm.tools_parser import build_parser as _build_parser

    return _build_parser(sys.modules[__name__])


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
