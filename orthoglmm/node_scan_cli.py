"""CLI support for internal-node scan orchestration."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from orthoglmm.tools_config import load_config_file


NODE_SCAN_CONFIG_ARG_NAMES = (
    "min_clade_size",
    "min_out_size",
    "min_total_positives",
    "node_prefilter_topk",
    "node_prefilter_min_abs_score",
    "node_screen_backend",
    "node_screen_topk",
    "node_screen_ridge_lambda",
    "node_screen_irls_steps",
    "node_screen_pad_nodes",
    "node_prune_similarity",
    "node_null_perms",
    "clade_blocks",
    "ridge_lambda",
    "focal_ridge_lambda",
    "neff_threshold",
    "rho_blend",
    "pad_length",
    "node_solver_backend",
    "node_use_firth",
    "node_pql_iterations",
    "node_solver_maxiter",
    "node_max_pql_dim",
    "seed",
    "run_stepwise",
    "stepwise_alpha",
    "max_origins",
)

NODE_SCAN_RUN_ARG_NAMES = (
    "prep_npz",
    "gene_tree_glob",
    "gene_tree_list",
    "species_tree",
    "out_prefix",
    "workers",
    "worker_threads",
    "node_null_task",
    "node_null_shard_index",
    "node_null_n_shards",
    "observed_summary",
    "node_null_input",
)

NODE_SCAN_CONTROL_ARGS = {
    "config",
    "write_config_template",
    "orthofinder_results",
    "outdir",
    "dry_run",
}

NODE_SCAN_DEFAULTS = {
    "min_clade_size": 3,
    "min_out_size": 10,
    "min_total_positives": 2,
    "node_prefilter_topk": 0,
    "node_prefilter_min_abs_score": 0.0,
    "node_screen_backend": "jax-ridge",
    "node_screen_topk": 64,
    "node_screen_ridge_lambda": 1.0,
    "node_screen_irls_steps": 8,
    "node_screen_pad_nodes": 0,
    "node_prune_similarity": 0.95,
    "node_null_perms": 200,
    "clade_blocks": 16,
    "ridge_lambda": 0.05,
    "focal_ridge_lambda": 1e-4,
    "neff_threshold": 15.0,
    "rho_blend": 0.0,
    "pad_length": None,
    "node_solver_backend": "auto",
    "node_use_firth": True,
    "node_pql_iterations": 3,
    "node_solver_maxiter": 1000,
    "node_max_pql_dim": 512,
    "seed": 0,
    "run_stepwise": True,
    "stepwise_alpha": 0.05,
    "max_origins": 3,
    "workers": 1,
    "worker_threads": 1,
    "node_null_task": "full",
    "node_null_shard_index": 0,
    "node_null_n_shards": 1,
    "node_null_input": None,
    "observed_summary": None,
}

NODE_SCAN_ALLOWED_ARGS = (
    set(NODE_SCAN_CONFIG_ARG_NAMES)
    | set(NODE_SCAN_RUN_ARG_NAMES)
    | NODE_SCAN_CONTROL_ARGS
)

NODE_SCAN_TOML_TEMPLATE = """# OrthoGLMM internal-node scan config.
# Run with:
# pixi run node-scan --config node_scan.toml --dry-run
# pixi run node-scan --config node_scan.toml

[inputs]
prep_npz = "runs/trait/prep.npz"
orthofinder_results = "Results_May11"
species_tree = "inputs/species_tree.nwk"

[outputs]
outdir = "node_scan"

[scan]
node_null_task = "full"
node_null_perms = 200
min_clade_size = 3
min_out_size = 10
min_total_positives = 2
run_stepwise = true

[performance]
workers = 8
worker_threads = 1
pad_length = 89
node_prefilter_topk = 128
node_screen_topk = 16
node_screen_pad_nodes = 128
node_solver_backend = "auto"
node_use_firth = true
node_pql_iterations = 3
node_solver_maxiter = 1000
node_max_pql_dim = 512
"""

NODE_SCAN_YAML_TEMPLATE = """# OrthoGLMM internal-node scan config.
# Run with:
# pixi run node-scan --config node_scan.yaml --dry-run
# pixi run node-scan --config node_scan.yaml

inputs:
  prep_npz: runs/trait/prep.npz
  orthofinder_results: Results_May11
  species_tree: inputs/species_tree.nwk
outputs:
  outdir: node_scan
scan:
  node_null_task: full
  node_null_perms: 200
  min_clade_size: 3
  min_out_size: 10
  min_total_positives: 2
  run_stepwise: true
performance:
  workers: 8
  worker_threads: 1
  pad_length: 89
  node_prefilter_topk: 128
  node_screen_topk: 16
  node_screen_pad_nodes: 128
  node_solver_backend: auto
  node_use_firth: true
  node_pql_iterations: 3
  node_solver_maxiter: 1000
  node_max_pql_dim: 512
"""


def node_scan_config_from_args(args: argparse.Namespace):
    from orthoglmm.node_scan import NodeScanConfig

    return NodeScanConfig(
        min_clade_size=args.min_clade_size,
        min_out_size=args.min_out_size,
        min_total_positives=args.min_total_positives,
        node_prefilter_topk=args.node_prefilter_topk,
        node_prefilter_min_abs_score=args.node_prefilter_min_abs_score,
        node_screen_backend=args.node_screen_backend,
        node_screen_topk=args.node_screen_topk,
        node_screen_ridge_lambda=args.node_screen_ridge_lambda,
        node_screen_irls_steps=args.node_screen_irls_steps,
        node_screen_pad_nodes=args.node_screen_pad_nodes,
        node_prune_similarity=args.node_prune_similarity,
        node_null_perms=args.node_null_perms,
        clade_blocks=args.clade_blocks,
        ridge_lambda=args.ridge_lambda,
        focal_ridge_lambda=args.focal_ridge_lambda,
        neff_threshold=args.neff_threshold,
        rho_blend=args.rho_blend,
        pad_length=args.pad_length,
        node_solver_backend=args.node_solver_backend,
        node_use_firth=args.node_use_firth,
        node_pql_iterations=args.node_pql_iterations,
        node_solver_maxiter=args.node_solver_maxiter,
        node_max_pql_dim=args.node_max_pql_dim,
        seed=args.seed,
        run_stepwise=args.run_stepwise,
        stepwise_alpha=args.stepwise_alpha,
        max_origins=args.max_origins,
    )


def node_scan_template(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".toml":
        return NODE_SCAN_TOML_TEMPLATE
    return NODE_SCAN_YAML_TEMPLATE


def _first_matching_tree_pattern(root: Path) -> Path | None:
    tree_patterns = [
        root / "Resolved_Gene_Trees" / "OG*_tree.txt",
        root / "Resolved_Gene_Trees" / "*_tree.txt",
        root / "Gene_Trees" / "OG*_tree.txt",
        root / "Gene_Trees" / "*_tree.txt",
    ]
    for pattern in tree_patterns:
        if glob.glob(str(pattern)):
            return pattern
    return None


def _combined_tree_files(root: Path) -> list[str]:
    monoliths = [
        root / "Resolved_Gene_Trees" / "Resolved_Gene_Trees.txt",
        root / "Gene_Trees" / "Gene_Trees.txt",
    ]
    return [str(path) for path in monoliths if path.exists()]


def _missing_gene_tree_message(root: Path) -> str:
    found = _combined_tree_files(root)
    extra = (
        f" Found combined tree file(s): {found}. Split them into per-OG tree files or pass --gene-tree-list."
        if found
        else ""
    )
    return (
        f"Could not discover per-OG gene trees under --orthofinder-results {root}."
        + extra
    )


def discover_node_scan_orthofinder_paths(args: argparse.Namespace) -> None:
    root_value = getattr(args, "orthofinder_results", None)
    if not root_value:
        return
    if getattr(args, "gene_tree_glob", None) or getattr(args, "gene_tree_list", None):
        return
    root = Path(root_value)
    pattern = _first_matching_tree_pattern(root)
    if pattern is not None:
        args.gene_tree_glob = str(pattern)
        return
    raise SystemExit(_missing_gene_tree_message(root))


def _node_scan_output_stem(args: argparse.Namespace) -> str:
    task = getattr(args, "node_null_task", None) or "full"
    shard_index = int(getattr(args, "node_null_shard_index", 0) or 0)
    if task == "fit":
        return f"node_fit_{shard_index}"
    if task == "fit-nulls":
        return f"node_null_{shard_index}"
    if task == "apply":
        return "node_scan_applied"
    if int(getattr(args, "node_null_perms", 200) or 0) == 0:
        return "node_observed"
    return "node_scan"


def apply_node_scan_outdir(args: argparse.Namespace) -> None:
    outdir_value = getattr(args, "outdir", None)
    if outdir_value is None or getattr(args, "out_prefix", None) is not None:
        return
    outdir = Path(outdir_value)
    args.out_prefix = str(outdir / _node_scan_output_stem(args))


def resolved_node_scan_config(args: argparse.Namespace) -> dict[str, object]:
    keys = sorted(NODE_SCAN_ALLOWED_ARGS)
    return {key: getattr(args, key, None) for key in keys}


def _write_node_scan_template_if_requested(args: argparse.Namespace) -> None:
    template_path = getattr(args, "write_config_template", None)
    if not template_path:
        return
    path = Path(template_path)
    path.write_text(node_scan_template(path), encoding="utf-8")
    raise SystemExit(0)


def _merge_node_scan_config(args: argparse.Namespace) -> None:
    config_path = getattr(args, "config", None)
    if not config_path:
        return

    config = load_config_file(config_path)
    unknown = sorted(set(config) - NODE_SCAN_ALLOWED_ARGS)
    if unknown:
        raise SystemExit(f"Unknown node-scan config keys: {unknown}")
    for name, value in config.items():
        _merge_node_scan_config_value(args, name, value)


def _merge_node_scan_config_value(
    args: argparse.Namespace, name: str, value: object
) -> None:
    current_value = getattr(args, name, None)
    if current_value is None:
        setattr(args, name, value)
        return
    if name in {"run_stepwise", "dry_run"} and value and not current_value:
        setattr(args, name, bool(value))


def _apply_node_scan_defaults(args: argparse.Namespace) -> None:
    for name, value in NODE_SCAN_DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)


def prepare_node_scan_args(args: argparse.Namespace) -> None:
    _write_node_scan_template_if_requested(args)
    _merge_node_scan_config(args)
    _apply_node_scan_defaults(args)
    discover_node_scan_orthofinder_paths(args)
    apply_node_scan_outdir(args)


def _validate_node_scan_apply_args(args: argparse.Namespace) -> None:
    if not args.observed_summary or not args.node_null_input:
        raise SystemExit(
            "--node-null-task apply requires --observed-summary and at least one --node-null-input"
        )


def _missing_node_scan_run_inputs(args: argparse.Namespace) -> list[str]:
    missing = []
    if not args.prep_npz:
        missing.append("--prep-npz")
    if not args.species_tree:
        missing.append("--species-tree")
    if not (args.gene_tree_glob or args.gene_tree_list):
        missing.append("a gene-tree input")
    return missing


def validate_node_scan_args(args: argparse.Namespace) -> None:
    if not args.out_prefix:
        raise SystemExit(
            "--node-scan requires --out-prefix or --outdir via CLI or --config"
        )
    if args.node_null_task == "apply":
        _validate_node_scan_apply_args(args)
        return
    if _missing_node_scan_run_inputs(args):
        raise SystemExit(
            f"--node-null-task {args.node_null_task} requires --prep-npz, --species-tree, and a gene-tree input"
        )


def run_node_scan_for_task(args: argparse.Namespace, config) -> dict:
    from orthoglmm.node_scan import (
        run_node_scan,
        run_node_scan_apply_shards,
        run_node_scan_fit_shard,
        run_node_scan_null_shard,
    )

    if args.node_null_task == "apply":
        return run_node_scan_apply_shards(
            observed_summary=args.observed_summary,
            node_null_inputs=args.node_null_input,
            out_prefix=args.out_prefix,
        )
    if args.node_null_task == "fit":
        return run_node_scan_fit_shard(
            prep_npz=args.prep_npz,
            species_tree=args.species_tree,
            out_prefix=args.out_prefix,
            gene_tree_glob=args.gene_tree_glob,
            gene_tree_list=args.gene_tree_list,
            config=config,
            workers=args.workers,
            worker_threads=args.worker_threads,
            shard_index=args.node_null_shard_index,
            n_shards=args.node_null_n_shards,
        )
    if args.node_null_task == "fit-nulls":
        return run_node_scan_null_shard(
            prep_npz=args.prep_npz,
            species_tree=args.species_tree,
            out_prefix=args.out_prefix,
            gene_tree_glob=args.gene_tree_glob,
            gene_tree_list=args.gene_tree_list,
            config=config,
            workers=args.workers,
            worker_threads=args.worker_threads,
            shard_index=args.node_null_shard_index,
            n_shards=args.node_null_n_shards,
        )
    return run_node_scan(
        prep_npz=args.prep_npz,
        species_tree=args.species_tree,
        out_prefix=args.out_prefix,
        gene_tree_glob=args.gene_tree_glob,
        gene_tree_list=args.gene_tree_list,
        config=config,
        workers=args.workers,
        worker_threads=args.worker_threads,
    )


def cmd_node_scan(args: argparse.Namespace) -> None:
    prepare_node_scan_args(args)
    if getattr(args, "dry_run", False):
        print(json.dumps(resolved_node_scan_config(args), indent=2, sort_keys=True))
        return
    config = node_scan_config_from_args(args)
    validate_node_scan_args(args)
    outputs = run_node_scan_for_task(args, config)
    for label, path in outputs.items():
        print(f"Wrote {label}: {path}")
