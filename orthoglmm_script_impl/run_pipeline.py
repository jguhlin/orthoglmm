#!/usr/bin/env python3
"""One-command pipeline: prepare → solve → calibrate → QQ plots.

Wraps the individual scripts with recommended defaults so a typical run is:

    pixi run pipeline \
      --species-list species.txt \
      --cov-matrix covariance.txt \
      --phenotype-file traits.tsv \
      --phenotype-columns Eusocial Sociality \
      --species-tree species_tree.nwk \
      --gene-tree-glob 'data/OG*_tree.txt' \
      --outdir runs/my_analysis

For each phenotype this runs:
  1. prepare_data.py   → {outdir}/{trait}/work/prep.npz
  2. solver            → {outdir}/{trait}/output/genome_wide_stats.*
  3. calibrate.py      → {outdir}/{trait}/output/calibrated_*
  4. qq_plots          → {outdir}/{trait}/output/qq/
  5. summarize         → {outdir}/{trait}/output/calibrated_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import textwrap
import tomllib
from pathlib import Path

from orthoglmm.runtime import (
    child_resource_delta,
    process_runtime_summary,
    resource_snapshot,
)


_PIPELINE_PRESETS: dict[str, dict[str, int]] = {
    "smoke": {
        "solver_null_ogs": 40,
        "solver_null_perms": 25,
        "solver_null_min_pool": 10,
        "solver_reps_per_bin": 1,
        "top_n": 200,
    },
    "standard": {
        "solver_null_ogs": 400,
        "solver_null_perms": 200,
        "solver_null_min_pool": 10,
        "solver_reps_per_bin": 3,
        "top_n": 2000,
    },
    "deep": {
        "solver_null_ogs": 400,
        "solver_null_perms": 1000,
        "solver_null_min_pool": 1000,
        "solver_reps_per_bin": 10,
        "top_n": 2000,
    },
}


_GENE_SOURCE_DESTS = {
    "gene_tree_glob",
    "gene_tree_list",
    "count_matrix",
    "feature_matrix",
    "orthofinder_results",
}


def _run(cmd: list[str], label: str) -> dict[str, object]:
    """Run a subprocess, stream output, and raise on failure."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  $ {' '.join(cmd)}\n")
    t0 = time.time()
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = (
        repo_root
        if not env.get("PYTHONPATH")
        else repo_root + os.pathsep + env["PYTHONPATH"]
    )
    child_before = resource_snapshot(resource.RUSAGE_CHILDREN)
    result = subprocess.run(cmd, check=False, env=env)
    elapsed = time.time() - t0
    child_after = resource_snapshot(resource.RUSAGE_CHILDREN)
    record: dict[str, object] = {
        "label": label,
        "command": cmd,
        "elapsed_seconds": elapsed,
        "returncode": int(result.returncode),
        "resources": child_resource_delta(child_before, child_after),
    }
    if result.returncode != 0:
        print(f"\nFAILED ({elapsed:.0f}s): {label}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"  Done ({elapsed:.0f}s)")
    return record


def _print_step(cmd: list[str], label: str) -> None:
    """Print a pipeline command without executing it."""

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  $ {' '.join(cmd)}")


def _append_gene_source(cmd: list[str], args: argparse.Namespace) -> list[str]:
    """Append the selected gene source arguments to a command."""

    if getattr(args, "count_matrix", None):
        _append_count_matrix_source(cmd, args)
    elif getattr(args, "feature_matrix", None):
        _append_feature_matrix_source(cmd, args)
    elif getattr(args, "orthofinder_results", None):
        _append_hog_options(cmd, args)
    elif getattr(args, "gene_tree_list", None):
        cmd += ["--gene-tree-list", args.gene_tree_list]
    else:
        cmd += ["--gene-tree-glob", args.gene_tree_glob]
    return cmd


def _append_count_matrix_source(cmd: list[str], args: argparse.Namespace) -> None:
    cmd += ["--count-matrix", args.count_matrix]
    if getattr(args, "count_matrix_sep", None):
        cmd += ["--count-matrix-sep", args.count_matrix_sep]


def _append_feature_matrix_source(cmd: list[str], args: argparse.Namespace) -> None:
    cmd += ["--feature-matrix", args.feature_matrix]
    if getattr(args, "feature_metadata", None):
        cmd += ["--feature-metadata", args.feature_metadata]
    if getattr(args, "feature_matrix_sep", None):
        cmd += ["--feature-matrix-sep", args.feature_matrix_sep]


def _append_hog_options(cmd: list[str], args: argparse.Namespace) -> list[str]:
    cmd += ["--orthofinder-results", args.orthofinder_results]
    cmd += [
        "--hog-prune-similarity",
        str(getattr(args, "hog_prune_similarity", 0.95)),
    ]
    cmd += ["--hog-max-per-parent", str(getattr(args, "hog_max_per_parent", 0))]
    cmd += ["--hog-levels", str(getattr(args, "hog_levels", "auto"))]
    if not getattr(args, "include_orthogroups", True):
        cmd += ["--no-include-orthogroups"]
    if not getattr(args, "include_hogs", True):
        cmd += ["--no-include-hogs"]
    if not getattr(args, "include_duplications", True):
        cmd += ["--no-include-duplications"]
    if not getattr(args, "include_xenologs", True):
        cmd += ["--no-include-xenologs"]
    return cmd


def _append_solver_backend_options(
    cmd: list[str], args: argparse.Namespace
) -> list[str]:
    _append_optional_flag(
        cmd, args, "solver_backend", "--solver-backend", require_truthy=True
    )
    _append_optional_flag(cmd, args, "max_pql_dim", "--max-pql-dim")
    _append_optional_flag(cmd, args, "pql_iterations", "--pql-iterations")
    _append_optional_flag(cmd, args, "solver_maxiter", "--solver-maxiter")
    _append_optional_flag(
        cmd, args, "firth_policy", "--firth-policy", require_truthy=True
    )
    _append_optional_flag(cmd, args, "firth_max_iter", "--firth-max-iter")
    _append_optional_flag(cmd, args, "firth_tol", "--firth-tol")
    return cmd


def _append_optional_flag(
    cmd: list[str],
    args: argparse.Namespace,
    dest: str,
    flag: str,
    *,
    require_truthy: bool = False,
) -> None:
    value = getattr(args, dest, None)
    if value is None or (require_truthy and not value):
        return
    cmd += [flag, str(value)]


def _append_calibration_gene_source(
    cmd: list[str], args: argparse.Namespace
) -> list[str]:
    """Append calibrator gene source args, using solver metadata for OrthoFinder."""

    if getattr(args, "orthofinder_results", None):
        return cmd
    return _append_gene_source(cmd, args)


def _append_matrix_options(cmd: list[str], args: argparse.Namespace) -> list[str]:
    """Append matrix streaming/cache flags shared by solver and calibrator."""

    _append_optional_flag(
        cmd, args, "matrix_cache", "--matrix-cache", require_truthy=True
    )
    _append_optional_flag(
        cmd,
        args,
        "matrix_read_batch_size",
        "--matrix-read-batch-size",
        require_truthy=True,
    )
    _append_optional_flag(
        cmd,
        args,
        "feature_matrix_read_chunksize",
        "--feature-matrix-read-chunksize",
        require_truthy=True,
    )
    _append_optional_flag(
        cmd,
        args,
        "matrix_cache_layout",
        "--matrix-cache-layout",
        require_truthy=True,
    )
    return cmd


def _resolve_pipeline_solver_null_scheme(args: argparse.Namespace) -> str:
    """Resolve pipeline-level automatic calibration scheme selection."""

    if args.solver_null_scheme != "auto":
        return args.solver_null_scheme
    return "fixed_trait_clade" if args.species_tree else "phylo_matched"


def _resolve_pipeline_solver_null_binning(args: argparse.Namespace) -> str:
    """Resolve pipeline-level automatic null-pooling selection."""

    if args.solver_null_binning != "auto":
        return args.solver_null_binning
    scheme = _resolve_pipeline_solver_null_scheme(args)
    if scheme == "fixed_trait_clade":
        return "hybrid"
    if scheme in {"phylo_matched", "liability", "rank_match"}:
        return "matched"
    return "global"


def build_prepare_command(
    args: argparse.Namespace, trait: str, prep_prefix: str
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "orthoglmm.prepare_data_cli",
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
    args: argparse.Namespace,
    prep_prefix: str,
    output_dir: str,
    stats_csv: str,
    solver_meta: str,
    solver_summary: str,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "orthoglmm.run_ridge_solver_cli",
        "--prep-npz",
        prep_prefix + ".npz",
        "--output-dir",
        output_dir,
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--auto-rho",
        "--out-csv",
        stats_csv,
        "--out-format",
        args.out_format,
        "--out-meta",
        solver_meta,
        "--out-summary",
        solver_summary,
    ]
    if getattr(args, "build_matrix_cache", False):
        cmd += ["--build-matrix-cache"]
    _append_matrix_options(cmd, args)
    _append_solver_backend_options(cmd, args)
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
        "-m",
        "orthoglmm.calibrate_results_cli",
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
        _resolve_pipeline_solver_null_scheme(args),
        "--solver-null-binning",
        _resolve_pipeline_solver_null_binning(args),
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
    _append_calibration_gene_source(cmd, args)
    _append_matrix_options(cmd, args)
    _append_solver_backend_options(cmd, args)
    resolved_scheme = _resolve_pipeline_solver_null_scheme(args)
    if args.species_tree and resolved_scheme in {"clade", "fixed_trait_clade"}:
        cmd += ["--species-tree", args.species_tree]
    return cmd


def _normalize_config_key(key: str) -> str:
    return str(key).strip().replace("-", "_")


def _flatten_config_mapping(
    config: dict, *, prefix: tuple[str, ...] = ()
) -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in config.items():
        norm_key = _normalize_config_key(key)
        if isinstance(value, dict):
            nested = _flatten_config_mapping(value, prefix=(*prefix, norm_key))
            for nested_key, nested_value in nested.items():
                if nested_key in flat:
                    dotted = ".".join((*prefix, norm_key, nested_key))
                    raise ValueError(f"Duplicate pipeline config key: {dotted}")
                flat[nested_key] = nested_value
            continue
        if norm_key in flat:
            dotted = ".".join((*prefix, norm_key))
            raise ValueError(f"Duplicate pipeline config key: {dotted}")
        flat[norm_key] = value
    return flat


def load_pipeline_config(path: str | Path) -> dict[str, object]:
    """Load a flat pipeline config from TOML, JSON, or YAML.

    Config keys use argparse destinations, so both `species_list` and
    `species-list` are accepted. Nested sections are only organizational; the
    leaf keys are flattened into normal CLI option names.
    """

    config_path = Path(path)
    try:
        text = config_path.read_text()
    except OSError as exc:
        raise ValueError(
            f"Could not read pipeline config {config_path}: {exc}"
        ) from exc

    data = _parse_pipeline_config_text(text, config_path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Pipeline config must be a mapping/object")
    return _flatten_config_mapping(data)


def _parse_pipeline_config_text(text: str, config_path: Path):
    suffix = config_path.suffix.lower()
    if suffix == ".toml":
        return tomllib.loads(text)
    if suffix == ".json":
        return json.loads(text)
    if suffix in {".yaml", ".yml"}:
        return _load_yaml_config(text)
    raise ValueError(
        f"Unsupported pipeline config extension for {config_path}; use .toml, .json, .yaml, or .yml"
    )


def _load_yaml_config(text: str):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError(
            "YAML pipeline configs require PyYAML; use .toml/.json or install PyYAML"
        ) from exc
    return yaml.safe_load(text)


def _parser_destinations(parser: argparse.ArgumentParser) -> set[str]:
    return {
        action.dest
        for action in parser._actions
        if action.dest not in {"help", "config"} and action.option_strings
    }


def _argv_explicit_dests(argv: list[str], parser: argparse.ArgumentParser) -> set[str]:
    option_to_dest = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
    }
    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        dest = option_to_dest.get(option)
        if dest:
            explicit.add(dest)
    if explicit.intersection(_GENE_SOURCE_DESTS):
        explicit.update(_GENE_SOURCE_DESTS)
    return explicit


def _config_defaults_argv(
    config: dict[str, object],
    *,
    parser: argparse.ArgumentParser,
    user_argv: list[str],
) -> list[str]:
    valid_dests = _parser_destinations(parser)
    explicit_dests = _argv_explicit_dests(user_argv, parser)
    out: list[str] = []
    for key, value in config.items():
        dest = _normalize_config_key(key)
        if dest not in valid_dests:
            raise ValueError(f"Unknown pipeline config key: {key}")
        if dest in explicit_dests or value is None:
            continue
        out.extend(_config_value_argv(dest, value))
    return out


def _config_value_argv(dest: str, value: object) -> list[str]:
    flag = f"--{dest.replace('_', '-')}"
    if isinstance(value, bool):
        return [flag] if value else []
    if isinstance(value, (list, tuple)):
        return [flag, *(str(item) for item in value)]
    return [flag, str(value)]


def apply_pipeline_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill preset-driven defaults after CLI/config parsing."""

    preset = args.preset
    if preset not in _PIPELINE_PRESETS:
        raise ValueError(
            f"Unsupported pipeline preset {preset!r}; choose from {sorted(_PIPELINE_PRESETS)}"
        )
    for dest, value in _PIPELINE_PRESETS[preset].items():
        if getattr(args, dest, None) is None:
            setattr(args, dest, value)
    return args


def pipeline_config_template(path: str | Path | None = None) -> str:
    """Return a pipeline config template with production-safe defaults."""

    suffix = Path(path).suffix.lower() if path is not None else ".toml"
    if suffix == ".toml":
        return textwrap.dedent(
            """\
            # OrthoGLMM one-command pipeline config.
            # Run with:
            # pixi run pipeline --config run.toml --dry-run
            # pixi run pipeline --config run.toml

            [inputs]
            species_list = "species_list.txt"
            cov_matrix = "covariance_matrix.txt"
            phenotype_file = "phenotypes.tsv"
            phenotype_columns = ["TraitA", "TraitB"]
            species_tree = "species_tree.nwk"

            [gene_data]
            # Pick exactly one gene data source.
            gene_tree_glob = "data/OG*_tree.txt"
            # gene_tree_list = "gene_trees.txt"
            # count_matrix = "Orthogroups.GeneCount.tsv"
            # orthofinder_results = "Results_May11"
            # count_matrix_sep = "\\t"

            [features]
            include_orthogroups = true
            include_hogs = true
            include_duplications = true
            include_xenologs = true
            hog_prune_similarity = 0.95
            hog_max_per_parent = 0
            hog_levels = "auto"

            [covariates]
            # covariate_columns = ["GC"]
            # busco_column = "BUSCO"

            [calibration]
            preset = "standard"
            solver_null_scheme = "auto"
            solver_null_binning = "auto"

            [output]
            outdir = "runs/orthoglmm"
            out_format = "both"
            """
        )

    return textwrap.dedent(
        """\
        # OrthoGLMM one-command pipeline config.
        # Run with: pixi run pipeline --config run.yaml
        species_list: species_list.txt
        cov_matrix: covariance_matrix.txt
        phenotype_file: phenotypes.tsv
        phenotype_columns:
          - TraitA
          - TraitB

        # Pick exactly one gene data source.
        gene_tree_glob: "data/OG*_tree.txt"
        # gene_tree_list: gene_trees.txt
        # count_matrix: Orthogroups.GeneCount.tsv
        # orthofinder_results: Results_May11
        # count_matrix_sep: "\\t"

        # OrthoFinder feature defaults.
        include_orthogroups: true
        include_hogs: true
        include_duplications: true
        include_xenologs: true
        hog_prune_similarity: 0.95
        hog_max_per_parent: 0
        hog_levels: auto

        # Recommended for structured binary traits. If omitted, auto calibration
        # falls back to phylo_matched instead of requiring a species tree.
        species_tree: species_tree.nwk

        # Optional covariates.
        # covariate_columns: [GC]
        # busco_column: BUSCO

        # Calibration budget: smoke, standard, or deep.
        preset: standard
        solver_null_scheme: auto
        solver_null_binning: auto

        outdir: runs/orthoglmm
        out_format: both
        """
    )


def write_pipeline_config_template(path: str | Path) -> Path:
    """Write a config template and return its path."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pipeline_config_template(out_path))
    return out_path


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


def build_result_summary_command(results_csv: str, summary_json: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "orthoglmm.tools",
        "summarize",
        "--results",
        results_csv,
        "--out",
        summary_json,
    ]


def build_shortlist_command(
    args: argparse.Namespace, prep_prefix: str, cal_prefix: str, output_dir: Path
) -> list[str]:
    cmd = [sys.executable, "-m", "orthoglmm.tools", "shortlist", "--results",
           cal_prefix + "_genome_wide_stats.csv", "--outdir", str(output_dir)]
    matrix = getattr(args, "feature_matrix", None)
    sep = getattr(args, "feature_matrix_sep", None) or "\t"
    if getattr(args, "count_matrix", None):
        matrix = args.count_matrix
        sep = getattr(args, "count_matrix_sep", None) or "auto"
    elif not matrix and getattr(args, "orthofinder_results", None):
        matrix = str(output_dir / "orthofinder_features_matrix.tsv")
        sep = "\t"
    if matrix:
        cmd += ["--prep-npz", prep_prefix + ".npz", "--feature-matrix", matrix,
                "--feature-matrix-sep", sep]
    return cmd


def _existing_relative_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )


def _write_trait_summary_files(trait_dir: Path, output_dir: Path) -> Path:
    summary_files = output_dir / "summary_files.txt"
    summary_files.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(output_dir / rel) for rel in _existing_relative_files(output_dir)]
    summary_files.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return summary_files


def _write_pipeline_summary(
    args: argparse.Namespace,
    results: dict[str, Path],
    *,
    elapsed: float,
    step_records: list[dict[str, object]] | None = None,
) -> Path:
    root = Path(args.outdir)
    payload: dict[str, object] = {
        "stage": "pipeline",
        "outdir": str(root),
        "elapsed_seconds": elapsed,
        "runtime": process_runtime_summary(elapsed),
        "step_records": step_records or [],
        "phenotypes": list(results),
        "calibration": {
            "preset": args.preset,
            "solver_null_scheme": _resolve_pipeline_solver_null_scheme(args),
            "solver_null_binning": _resolve_pipeline_solver_null_binning(args),
            "solver_null_ogs": int(args.solver_null_ogs),
            "solver_null_perms": int(args.solver_null_perms),
            "solver_reps_per_bin": int(args.solver_reps_per_bin),
        },
        "traits": {},
    }
    summary_paths: list[str] = []
    for trait, trait_dir in results.items():
        output_dir = trait_dir / "output"
        summary_files = _write_trait_summary_files(trait_dir, output_dir)
        trait_payload = {
            "trait_dir": str(trait_dir),
            "work_dir": str(trait_dir / "work"),
            "output_dir": str(output_dir),
            "summary_files": str(summary_files),
            "files": _existing_relative_files(output_dir),
        }
        payload["traits"][trait] = trait_payload
        summary_paths.append(str(summary_files))

    summary_path = root / "pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    root_summary_files = root / "summary_files.txt"
    root_summary_files.write_text(
        "\n".join([str(summary_path), *summary_paths]) + "\n", encoding="utf-8"
    )
    return summary_path


def _record_step(
    records: list[dict[str, object]] | None,
    trait: str,
    step: str,
    record: dict[str, object] | None,
) -> None:
    if records is None or record is None:
        return
    record["trait"] = trait
    record["step"] = step
    records.append(record)


def run_one_trait(
    args: argparse.Namespace,
    trait: str,
    step_records: list[dict[str, object]] | None = None,
) -> Path:
    """Run the full pipeline for a single phenotype column."""
    trait_dir = Path(args.outdir) / trait
    work_dir = trait_dir / "work"
    output_dir = trait_dir / "output"
    if not getattr(args, "dry_run", False):
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

    prep_prefix = str(work_dir / "prep")
    stats_csv = str(output_dir / "genome_wide_stats.csv")
    solver_meta = str(output_dir / "solver_meta.json")
    solver_summary = str(output_dir / "solver_summary.json")
    cal_prefix = str(output_dir / "calibrated")

    # ── Step 1: Prepare ──────────────────────────────────────────
    cmd = build_prepare_command(args, trait, prep_prefix)
    runner = _print_step if getattr(args, "dry_run", False) else _run
    _record_step(
        step_records,
        trait,
        "prepare",
        runner(cmd, f"[{trait}] Step 1/6: Prepare data"),
    )

    # ── Step 2: Solve ────────────────────────────────────────────
    cmd = build_solver_command(
        args,
        prep_prefix,
        str(output_dir),
        stats_csv,
        solver_meta,
        solver_summary,
    )
    _record_step(
        step_records,
        trait,
        "solver",
        runner(cmd, f"[{trait}] Step 2/6: Deterministic solver"),
    )

    # ── Step 3: Calibrate ────────────────────────────────────────
    cmd = build_calibrate_command(args, prep_prefix, stats_csv, solver_meta, cal_prefix)
    _record_step(
        step_records,
        trait,
        "calibrate",
        runner(cmd, f"[{trait}] Step 3/6: Calibrate (solver-permutation)"),
    )

    # ── Step 4: QQ plots ─────────────────────────────────────────
    qq_dir = str(output_dir / "qq")
    cmd = build_qq_command(cal_prefix, qq_dir)
    _record_step(
        step_records,
        trait,
        "qq",
        runner(cmd, f"[{trait}] Step 4/6: QQ plots"),
    )

    # ── Step 5: Result summary ───────────────────────────────────
    summary_json = str(output_dir / "calibrated_summary.json")
    cmd = build_result_summary_command(cal_prefix + "_genome_wide_stats.csv", summary_json)
    _record_step(
        step_records,
        trait,
        "summarize",
        runner(cmd, f"[{trait}] Step 5/6: Summarize calibrated results"),
    )

    cmd = build_shortlist_command(args, prep_prefix, cal_prefix, output_dir)
    _record_step(step_records, trait, "shortlist", runner(cmd, f"[{trait}] Step 6/6: Exploratory shortlist"))

    if getattr(args, "dry_run", False):
        print(f"\n  Dry-run plan for '{trait}' targets: {output_dir}/")
    else:
        _write_trait_summary_files(trait_dir, output_dir)
        print(f"\n  Results for '{trait}' in: {output_dir}/")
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
    --species-tree species_tree.nwk \\
    --gene-tree-glob 'data/OG*_tree.txt'

  # Multiple phenotypes, count matrix:
  pixi run pipeline \\
    --species-list species.txt --cov-matrix cov.txt \\
    --phenotype-file traits.tsv --phenotype-columns Eusocial Sociality BodyMass \\
    --species-tree species_tree.nwk \\
    --count-matrix gene_counts.tsv \\
    --outdir runs/multi_trait

  # With covariates and production clade-block calibration:
  pixi run pipeline \\
    --species-list species.txt --cov-matrix cov.txt \\
    --phenotype-file traits.tsv --phenotype-columns Eusocial \\
    --gene-tree-glob 'data/OG*_tree.txt' \\
    --covariate-columns GC --busco-column BUSCO \\
    --solver-null-scheme fixed_trait_clade --species-tree species.tre

  # TOML config file with CLI override:
  pixi run pipeline --config runs/marine.toml --preset deep --outdir runs/marine_deep

  # Generate a starter config:
  pixi run pipeline --write-config-template run.toml
""",
    )

    p.add_argument(
        "--write-config-template",
        default=None,
        help="Write a starter TOML/YAML config and exit without running the pipeline. TOML is recommended.",
    )
    p.add_argument(
        "--config",
        default=None,
        help=(
            "Optional TOML/JSON/YAML config file. Keys match CLI option names; "
            "CLI flags override config values."
        ),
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
    gene_src.add_argument(
        "--feature-matrix",
        help="Normalized feature-by-species count matrix with feature IDs in first column",
    )
    gene_src.add_argument(
        "--orthofinder-results",
        help="OrthoFinder Results_* directory; scans HOGs, duplications, and xenolog burdens",
    )
    genes.add_argument(
        "--count-matrix-sep",
        default=None,
        help="Field separator for count matrix (default: auto-detect)",
    )
    genes.add_argument(
        "--feature-matrix-sep",
        default="\t",
        help="Field separator for feature matrix (default: tab)",
    )
    genes.add_argument(
        "--feature-metadata",
        default=None,
        help="Optional feature metadata TSV for --feature-matrix",
    )
    genes.add_argument(
        "--matrix-cache",
        default=None,
        help="Optional matrix cache directory for count/feature matrix scans",
    )
    genes.add_argument(
        "--build-matrix-cache",
        action="store_true",
        help="Build/update --matrix-cache before the solver step",
    )
    genes.add_argument(
        "--matrix-cache-layout",
        choices=["dense", "sparse"],
        default="dense",
        help="Matrix cache storage layout when building a cache",
    )
    genes.add_argument(
        "--matrix-read-batch-size",
        type=int,
        default=20000,
        help="Rows per batch when streaming text matrices or building caches",
    )
    genes.add_argument(
        "--feature-matrix-read-chunksize",
        type=int,
        default=20000,
        help="Rows per pandas chunk when streaming feature matrices",
    )
    genes.add_argument(
        "--include-orthogroups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include flat OrthoFinder orthogroup count features",
    )
    genes.add_argument(
        "--include-hogs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OrthoFinder HOG features",
    )
    genes.add_argument(
        "--include-duplications",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OrthoFinder duplication event and aggregate features",
    )
    genes.add_argument(
        "--include-xenologs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OrthoFinder putative xenolog burden features",
    )
    genes.add_argument(
        "--hog-prune-similarity",
        type=float,
        default=0.95,
        help="Jaccard threshold for phenotype-blind HOG pruning",
    )
    genes.add_argument(
        "--hog-max-per-parent",
        type=int,
        default=0,
        help="Maximum HOG representatives per parent orthogroup after pruning (0=unlimited)",
    )
    genes.add_argument(
        "--hog-levels",
        default="auto",
        help="HOG levels to scan: auto, all, or comma-separated levels such as N1,N25",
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
    solver.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
        help="Solver backend for observed and solver-null fits",
    )
    solver.add_argument(
        "--max-pql-dim",
        type=int,
        default=512,
        help="Maximum dense PQL dimension before scalable fallback",
    )
    solver.add_argument("--pql-iterations", type=int, default=3)
    solver.add_argument("--solver-maxiter", type=int, default=1000)
    solver.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
        help="When to run Bernoulli Firth refits for exact PQL fits",
    )
    solver.add_argument("--firth-max-iter", type=int, default=25)
    solver.add_argument("--firth-tol", type=float, default=1e-5)

    # ── Calibration tuning ───────────────────────────────────────
    cal = p.add_argument_group("calibration tuning")
    cal.add_argument(
        "--preset",
        choices=sorted(_PIPELINE_PRESETS),
        default="standard",
        help=(
            "Calibration budget preset: smoke for quick checks, standard for "
            "routine runs, deep for production validation (default: standard)"
        ),
    )
    cal.add_argument(
        "--solver-null-ogs",
        type=int,
        default=None,
        help="Number of orthogroups for null pool (default from --preset)",
    )
    cal.add_argument(
        "--solver-null-perms",
        type=int,
        default=None,
        help="Permutations per null orthogroup (default from --preset)",
    )
    cal.add_argument(
        "--solver-null-scheme",
        choices=[
            "auto",
            "iid",
            "clade",
            "fixed_trait_clade",
            "phylo_matched",
            "liability",
            "rank_match",
        ],
        default="auto",
        help=(
            "Solver null scheme (default: auto; uses fixed_trait_clade when "
            "--species-tree is provided, otherwise phylo_matched)"
        ),
    )
    cal.add_argument(
        "--solver-null-binning",
        choices=["auto", "global", "matched", "hybrid"],
        default="auto",
        help=(
            "Null pooling strategy (default: auto; hybrid for fixed_trait_clade, "
            "matched for phylo_matched, global for iid/clade)"
        ),
    )
    cal.add_argument(
        "--solver-null-min-pool",
        type=int,
        default=None,
        help="Min null z-scores for isotonic fit (default from --preset)",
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
        default=None,
        help="Representatives per non-empty calibration bin (default from --preset)",
    )
    cal.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top candidates to report (default from --preset)",
    )
    cal.add_argument(
        "--seed", type=int, default=42, help="Random seed for calibration (default: 42)"
    )

    # ── Output ───────────────────────────────────────────────────
    out = p.add_argument_group("output")
    out.add_argument(
        "--outdir", default="runs", help="Output directory (default: runs/)"
    )
    out.add_argument(
        "--out-format",
        choices=["csv", "parquet", "both"],
        default="both",
        help="Genome-wide solver output format (default: both). Use csv for dependency-light smoke runs.",
    )
    out.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned commands without executing them",
    )

    return p


def validate_pipeline_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Validate cross-argument requirements not expressible in argparse groups."""

    apply_pipeline_defaults(args)
    resolved_scheme = _resolve_pipeline_solver_null_scheme(args)
    if (
        resolved_scheme in {"clade", "fixed_trait_clade"}
        and not args.species_tree
        and args.solver_null_scheme != "auto"
    ):
        parser.error(
            f"--species-tree is required when using --solver-null-scheme {args.solver_null_scheme}"
        )
    if getattr(args, "build_matrix_cache", False) and not getattr(
        args, "matrix_cache", None
    ):
        parser.error("--build-matrix-cache requires --matrix-cache")


def parse_pipeline_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse pipeline args with optional config-file defaults."""

    user_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre.add_argument("--write-config-template", default=None)
    config_args, _ = pre.parse_known_args(user_argv)
    config_argv: list[str] = []
    if config_args.config:
        try:
            config_argv = _config_defaults_argv(
                load_pipeline_config(config_args.config),
                parser=parser,
                user_argv=user_argv,
            )
        except ValueError as exc:
            parser.error(str(exc))
    args = parser.parse_args([*config_argv, *user_argv])
    validate_pipeline_args(args, parser)
    return args


def main(argv: list[str] | None = None) -> None:
    user_argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--write-config-template", default=None)
    template_args, _ = pre.parse_known_args(user_argv)
    if template_args.write_config_template:
        out_path = write_pipeline_config_template(template_args.write_config_template)
        print(f"Wrote pipeline config template: {out_path}")
        return

    args = parse_pipeline_args(user_argv)

    print("OrthoGLMM Pipeline")
    print(f"  Phenotypes: {', '.join(args.phenotype_columns)}")
    print(f"  Output:     {args.outdir}/")
    print(
        "  Calibration: "
        f"{_resolve_pipeline_solver_null_scheme(args)} / "
        f"{_resolve_pipeline_solver_null_binning(args)} "
        f"({args.preset} preset)"
    )
    if args.dry_run:
        print("  Mode:        dry-run (commands will not execute)")

    t_total = time.time()
    results = {}
    step_records: list[dict[str, object]] = []
    for trait in args.phenotype_columns:
        trait_dir = run_one_trait(args, trait, step_records=step_records)
        results[trait] = trait_dir

    elapsed = time.time() - t_total
    summary_path = None
    if not args.dry_run:
        summary_path = _write_pipeline_summary(
            args, results, elapsed=elapsed, step_records=step_records
        )

    print(f"\n{'='*60}")
    print(f"  Pipeline complete ({elapsed:.0f}s)")
    print(f"{'='*60}")
    for trait, d in results.items():
        output_dir = d / "output"
        print(f"  {trait}:")
        print(f"    Output:     {output_dir}/")
        print(f"    Stats:      {output_dir}/calibrated_genome_wide_stats.csv")
        print(f"    Shortlists: {output_dir}/shortlist_{{features,families}}_top{{100,1000}}.tsv")
        print(f"    Top hits:   {output_dir}/calibrated_top_candidates.csv")
        print(f"    QQ plots:   {output_dir}/qq/")
        print(f"    Summary:    {output_dir}/calibrated_summary.json")
        print(f"    Calibrator: {output_dir}/calibrated_calibrator.json")
    if summary_path is not None:
        print(f"  Run summary: {summary_path}")


if __name__ == "__main__":
    main()
