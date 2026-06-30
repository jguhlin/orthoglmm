"""Solver-null task manifest command helpers for orthoglmm.tools."""

from __future__ import annotations

import argparse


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
