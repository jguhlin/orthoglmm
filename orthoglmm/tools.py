"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import shutil
import sys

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
from orthoglmm.tools_summary import (
    _finite_numeric_summary,
    _integer_range_summary,
    _orthoglmm_version,
    cmd_summarize,
    cmd_summarize_og,
    cmd_version,
)
from orthoglmm.tools_tasks import (
    cmd_apply_null,
    cmd_make_tasks,
    cmd_merge_null,
    cmd_plan_adaptive_nulls,
    cmd_run_tasks,
)


# ---------------------------------- doctor ----------------------------------


def cmd_doctor(args: argparse.Namespace) -> None:
    from orthoglmm.tools_doctor import cmd_doctor as _cmd_doctor

    _cmd_doctor(args, command_finder=shutil.which)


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


def build_parser() -> argparse.ArgumentParser:
    from orthoglmm.tools_parser import build_parser as _build_parser

    return _build_parser(sys.modules[__name__])


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
