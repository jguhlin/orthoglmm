"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import platform
import shutil
import sys
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from orthoglmm.statistics import (
    mid_p_upper_array,
    uniform_ks,
    valid_p_mask,
)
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
from orthoglmm.tools_config import (
    flatten_config as _flatten_config,
    load_config_file as _load_config_file,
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


# ---------------------------------- doctor ----------------------------------


def _doctor_status(label: str, ok: bool, detail: str = "") -> str:
    status = "OK" if ok else "FAIL"
    return f"[{status}] {label}" + (f" - {detail}" if detail else "")


def _doctor_warn(label: str, detail: str = "") -> str:
    return f"[WARN] {label}" + (f" - {detail}" if detail else "")


def _doctor_validate_sequence_config(path: str | Path) -> None:
    config = _load_config_file(path)
    allowed = set(_SEQUENCE_TRIAGE_ARG_NAMES) | _SEQUENCE_TRIAGE_CONTROL_ARGS
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_node_config(path: str | Path) -> None:
    config = _load_config_file(path)
    allowed = (
        set(_NODE_SCAN_CONFIG_ARG_NAMES)
        | set(_NODE_SCAN_RUN_ARG_NAMES)
        | _NODE_SCAN_CONTROL_ARGS
    )
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_pipeline_config(path: str | Path) -> None:
    import importlib.util as importlib_util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    spec = importlib_util.spec_from_file_location(
        "_orthoglmm_doctor_pipeline", script_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load {script_path}")
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_pipeline_config(path)


def cmd_doctor(args: argparse.Namespace) -> None:
    failures = 0
    warnings_count = 0
    print("OrthoGLMM doctor")

    for module in ("numpy", "pandas", "scipy", "dendropy", "jax"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures += 1
            print(_doctor_status(f"python module {module}", False, str(exc)))
        else:
            print(_doctor_status(f"python module {module}", True))

    try:
        importlib.import_module("pyarrow")
    except Exception as exc:
        warnings_count += 1
        print(_doctor_warn("optional python module pyarrow", str(exc)))
    else:
        print(_doctor_status("optional python module pyarrow", True))

    for command in ("diamond", "mafft", "mmseqs", "mcl"):
        path = shutil.which(command)
        if path:
            print(_doctor_status(f"optional command {command}", True, path))
        else:
            warnings_count += 1
            print(_doctor_warn(f"optional command {command}", "not found in PATH"))

    config_checks = [
        ("pipeline config", args.pipeline_config, _doctor_validate_pipeline_config),
        ("sequence config", args.sequence_config, _doctor_validate_sequence_config),
        ("node config", args.node_config, _doctor_validate_node_config),
    ]
    for label, path, validator in config_checks:
        if not path:
            continue
        try:
            validator(path)
        except Exception as exc:
            failures += 1
            print(_doctor_status(label, False, str(exc)))
        else:
            print(_doctor_status(label, True, str(path)))

    if failures:
        raise SystemExit(1)
    if warnings_count and args.strict:
        raise SystemExit(1)


# ------------------------------ evaluate-null ------------------------------


def _summarize_uniform_pvalues(
    name: str, arr: np.ndarray, bins: int, alpha: float
) -> dict:
    from scipy.stats import chisquare  # local import to keep base deps minimal

    x = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    x = x[valid_p_mask(x)]
    if x.size == 0:
        return {
            "name": name,
            "n": 0,
            "ks_D": np.nan,
            "ks_p": np.nan,
            "chi2": np.nan,
            "chi2_p": np.nan,
            "frac_le_0.01": np.nan,
            "frac_le_0.05": np.nan,
            "frac_le_0.10": np.nan,
            "q10": np.nan,
            "q50": np.nan,
            "q90": np.nan,
        }
    ks = uniform_ks(x)
    counts, _ = np.histogram(x, bins=np.linspace(0.0, 1.0, bins + 1))
    exp = np.full(bins, x.size / bins)
    chi2, chi2_p = chisquare(counts, f_exp=exp)
    return {
        "name": name,
        "n": int(x.size),
        "ks_D": float(ks["ks_d"]),
        "ks_p": float(ks["ks_p"]),
        "chi2": float(chi2),
        "chi2_p": float(chi2_p),
        "frac_le_0.01": float((x <= 0.01).mean()),
        "frac_le_0.05": float((x <= 0.05).mean()),
        "frac_le_0.10": float((x <= 0.10).mean()),
        "q10": float(np.quantile(x, 0.10)),
        "q50": float(np.quantile(x, 0.50)),
        "q90": float(np.quantile(x, 0.90)),
    }


def _evaluate_null_columns(df: pd.DataFrame, requested: Iterable[str]) -> list[str]:
    """Return requested p-value columns plus legacy isotonic columns if present."""

    cols = list(requested)
    for col in ("presence_iso", "copynumber_iso"):
        if col in df.columns and col not in cols:
            cols.append(col)
    return cols


def _format_uniform_summary(res: dict) -> str:
    return (
        f"- {res['name']}: n={res['n']}, KS D={res['ks_D']:.3f}, p={res['ks_p']:.3g}; "
        f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.3g}; "
        f"≤0.01={res['frac_le_0.01']:.3f}, ≤0.05={res['frac_le_0.05']:.3f}, ≤0.10={res['frac_le_0.10']:.3f}; "
        f"q10/50/90={res['q10']:.3f}/{res['q50']:.3f}/{res['q90']:.3f}"
    )


def _summarize_bayes_column(name: str, values: np.ndarray) -> dict[str, object]:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return {
        "name": name,
        "n": int(x.size),
        "frac_le_0.05": float((x <= 0.05).mean()) if x.size else float("nan"),
    }


def cmd_evaluate_null(args: argparse.Namespace) -> None:
    summary_path = Path(args.summary)
    if summary_path.is_dir():
        summary_path = summary_path / "null_suite_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)

    print("Calibration summary (Uniform(0,1) checks):")
    for col in _evaluate_null_columns(df, args.columns):
        if col not in df.columns:
            print(f"- {col}: [missing column]")
            continue
        res = _summarize_uniform_pvalues(
            col, df[col].dropna().to_numpy(), bins=args.bins, alpha=args.alpha
        )
        print(_format_uniform_summary(res))

    for bayes_col in ("presence_bayes", "copynumber_bayes"):
        if bayes_col in df.columns:
            res = _summarize_bayes_column(bayes_col, df[bayes_col].dropna().to_numpy())
            print(
                f"- {res['name']}: n={res['n']}, frac ≤0.05 = {res['frac_le_0.05']:.3f}"
            )


def cmd_build_calibrator(args: argparse.Namespace) -> None:
    from orthoglmm.nulls import build_calibrator_from_null_dirs

    out = build_calibrator_from_null_dirs([Path(args.null_dir)])
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote calibrator to {args.out}")
    for k in ("presence", "copynumber"):
        if out.get(k):
            print(
                f"  {k}: {out['n_points'][k]} points, {len(out[k]['z'])} steps; p@z=[{out[k]['p'][0]:.3f} @ {out[k]['z'][0]:.2f} ... {out[k]['p'][-1]:.3e} @ {out[k]['z'][-1]:.2f}]"
            )
        else:
            print(f"  {k}: no data")


def _extract_node_canary_zbeta(path: Path) -> list[float]:
    """Extract finite node-canary z_beta values from one result JSON."""
    try:
        obj = json.loads(path.read_text())
    except Exception as exc:
        warnings.warn(f"{path}: failed to read JSON: {exc}", UserWarning)
        return []

    node_canary = obj.get("node_canary_null") or {}
    values = node_canary.get("zbeta")
    if values is None:
        warnings.warn(f"{path}: missing node_canary_null.zbeta", UserWarning)
        return []
    if not isinstance(values, (list, tuple)):
        warnings.warn(f"{path}: node_canary_null.zbeta is not a list", UserWarning)
        return []
    if not values:
        warnings.warn(f"{path}: empty node_canary_null.zbeta", UserWarning)
        return []

    out: list[float] = []
    for idx, value in enumerate(values):
        try:
            z = float(value)
        except (TypeError, ValueError):
            warnings.warn(
                f"{path}: non-numeric node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
            continue
        if np.isfinite(z):
            out.append(z)
        else:
            warnings.warn(
                f"{path}: non-finite node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
    return out


def _build_node_calibrator_payload(
    json_glob: str,
    *,
    created: str | None = None,
) -> dict[str, object]:
    """Build an isotonic node-calibrator payload from result JSON files."""
    from orthoglmm.nulls import isotonic_decreasing_fit

    import glob

    zs: list[float] = []
    for path in sorted(glob.glob(json_glob)):
        zs.extend(_extract_node_canary_zbeta(Path(path)))
    if not zs:
        raise SystemExit(
            "No finite zbeta values found in node_canary_null across JSONs."
        )

    z_arr = np.asarray(zs, dtype=float)
    zs_sorted = np.sort(z_arr)
    pvals = mid_p_upper_array(zs_sorted, z_arr)
    zb, pb = isotonic_decreasing_fit(zs_sorted, pvals)
    if created is None:
        created = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    return {
        "stat": "z_beta",
        "tail": "upper",
        "source": json_glob,
        "created": created,
        "node": {"z": list(map(float, zb)), "p": list(map(float, pb))},
        "n_points": int(z_arr.size),
    }


def cmd_build_node_calibrator(args: argparse.Namespace) -> None:
    out = _build_node_calibrator_payload(args.json_glob)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        f"Wrote node calibrator to {args.out} "
        f"(n={out['n_points']}, steps={len(out['node']['z'])})"
    )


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


# ------------------------ trait-evolution-diagnostics -----------------------


def _trait_evolution_command(
    args: argparse.Namespace, *, rscript: str, script_path: Path
) -> list[str]:
    cmd = [
        rscript,
        str(script_path),
        "--tree",
        args.tree,
        "--phenotype-csv",
        args.phenotype_csv,
        "--species-column",
        args.species_column,
        "--trait-column",
        args.trait_column,
        "--out-csv",
        args.out_csv,
    ]
    if args.out_json:
        cmd.extend(["--out-json", args.out_json])
    return cmd


def cmd_trait_evolution(args: argparse.Namespace) -> None:
    import shutil
    import subprocess

    rscript = args.rscript or shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Rscript not found in PATH; install R or pass --rscript.")

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "trait_evolution_diagnostics.R"
    if not script_path.exists():
        raise SystemExit(f"Missing script: {script_path}")

    cmd = _trait_evolution_command(args, rscript=rscript, script_path=script_path)
    subprocess.run(cmd, check=True)


# --------------------------- residualize-trait ------------------------------


def _log10_safe(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return np.log10(arr)


def _prepare_residualization_inputs(
    df: pd.DataFrame,
    *,
    trait_column: str,
    covariate_columns: list[str],
    log10_trait: bool,
    log10_covariates: bool,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols = [trait_column] + list(covariate_columns)
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Missing columns: {missing_cols}")

    sub = df[cols].copy()
    sub = sub.apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    sub = sub[mask]
    if sub.empty:
        raise SystemExit("No rows left after dropping missing values.")

    y = sub[trait_column].to_numpy(dtype=float)
    X = sub[list(covariate_columns)].to_numpy(dtype=float)

    if log10_trait:
        if np.any(y <= 0):
            raise SystemExit("Trait has non-positive values; cannot log10.")
        y = _log10_safe(y)
    if log10_covariates:
        if np.any(X <= 0):
            raise SystemExit("Covariates have non-positive values; cannot log10.")
        X = _log10_safe(X)
    return sub, y, X


def _residualize_vectors(y: np.ndarray, X: np.ndarray, method: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if method == "sma":
        if X.shape[1] != 1:
            raise SystemExit("SMA requires exactly one covariate.")
        x = X[:, 0]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        sx = float(np.std(x, ddof=1))
        sy = float(np.std(y, ddof=1))
        if sx == 0 or sy == 0:
            raise SystemExit("Cannot compute SMA with zero variance.")
        r = float(np.corrcoef(x, y)[0, 1])
        slope = float(np.sign(r) * (sy / sx))
        intercept = float(y_mean - slope * x_mean)
        y_hat = intercept + slope * x
    else:
        X_design = np.column_stack([np.ones(len(y)), X])
        coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        y_hat = X_design @ coef
    return y - y_hat


def cmd_residualize_trait(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input_csv)
    sub, y, X = _prepare_residualization_inputs(
        df,
        trait_column=args.trait_column,
        covariate_columns=list(args.covariate_columns),
        log10_trait=args.log10_trait,
        log10_covariates=args.log10_covariates,
    )
    resid = _residualize_vectors(y, X, args.method)
    out_col = args.out_column or f"{args.trait_column}_resid"
    df[out_col] = np.nan
    df.loc[sub.index, out_col] = resid
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote residualized trait to {args.out_csv} (column: {out_col})")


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


def _load_run_ridge_solver_module():
    import importlib.util as importlib_util

    name = "orthoglmm_run_ridge_solver_script"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_ridge_solver.py"
    )
    spec = importlib_util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {script_path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _scan_feature_metadata_path(args: argparse.Namespace) -> str | None:
    return args.feature_metadata


def _append_value_arg(
    argv: list[str],
    flag: str,
    value: object,
) -> None:
    if value is None:
        return
    argv.extend([flag, str(value)])


def _append_truthy_arg(argv: list[str], flag: str, value: object) -> None:
    if value:
        _append_value_arg(argv, flag, value)


def _scan_base_argv(args: argparse.Namespace) -> list[str]:
    feature_metadata = _scan_feature_metadata_path(args)
    argv = [
        "--prep-npz",
        args.prep_npz,
        "--feature-matrix",
        args.feature_matrix,
        "--feature-matrix-sep",
        args.feature_matrix_sep,
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--rho-blend",
        str(args.rho_blend),
        "--pad-length",
        str(args.pad_length),
        "--chunk-index",
        str(args.chunk_index),
        "--n-chunks",
        str(args.n_chunks),
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--out-format",
        args.out_format,
        "--out-csv",
        args.out_csv,
        "--out-meta",
        args.out_meta,
    ]
    _append_truthy_arg(argv, "--feature-metadata", feature_metadata)
    _append_truthy_arg(argv, "--feature-type", args.feature_type)
    _append_truthy_arg(
        argv,
        "--feature-matrix-read-chunksize",
        args.feature_matrix_read_chunksize,
    )
    return argv


def _extend_scan_matrix_argv(argv: list[str], args: argparse.Namespace) -> None:
    _append_truthy_arg(argv, "--matrix-cache", args.matrix_cache)
    if args.build_matrix_cache:
        argv.append("--build-matrix-cache")
    _append_truthy_arg(argv, "--matrix-read-batch-size", args.matrix_read_batch_size)
    _append_truthy_arg(argv, "--matrix-cache-layout", args.matrix_cache_layout)


def _extend_scan_solver_argv(argv: list[str], args: argparse.Namespace) -> None:
    _append_truthy_arg(argv, "--solver-backend", args.solver_backend)
    _append_value_arg(argv, "--max-pql-dim", args.max_pql_dim)
    _append_value_arg(argv, "--screen-batch-size", args.screen_batch_size)
    _append_value_arg(argv, "--pql-iterations", args.pql_iterations)
    _append_value_arg(argv, "--solver-maxiter", args.solver_maxiter)
    _append_truthy_arg(argv, "--firth-policy", args.firth_policy)
    _append_value_arg(argv, "--firth-max-iter", args.firth_max_iter)
    _append_value_arg(argv, "--firth-tol", args.firth_tol)
    if args.auto_rho:
        argv.append("--auto-rho")


def _extend_scan_resume_argv(argv: list[str], args: argparse.Namespace) -> None:
    if args.resume:
        argv.append("--resume")
    _append_truthy_arg(argv, "--checkpoint-path", args.checkpoint_path)


def _scan_solver_argv(args: argparse.Namespace) -> list[str]:
    argv = _scan_base_argv(args)
    _extend_scan_matrix_argv(argv, args)
    _extend_scan_solver_argv(argv, args)
    _extend_scan_resume_argv(argv, args)
    return argv


def cmd_scan(args: argparse.Namespace) -> None:
    solver = _load_run_ridge_solver_module()
    argv = _scan_solver_argv(args)
    if args.dry_run:
        print("Dry run: would run ridge solver")
        print(" ".join(argv))
        return
    solver.main(solver.build_parser().parse_args(argv))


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
