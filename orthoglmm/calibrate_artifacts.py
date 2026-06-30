"""Artifact payload and file helpers for calibration runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def build_calibrator_payload(
    *,
    args,
    prep: dict,
    mode_payload: dict[str, dict],
    lam_hat: float,
) -> tuple[dict[str, object], dict]:
    cal_payload: dict[str, object] = {
        "stat": "z_beta",
        "calibration_backend": args.calibration_backend,
        "diagnostic_only": bool(args.calibration_backend == "parametric"),
        "lambda_hat": lam_hat,
        "n_eff": float(prep.get("n_eff", np.nan)),
        "rho_blend": args.rho_blend,
        "auto_rho": args.auto_rho,
        "modes": {k: v for k, v in mode_payload.items() if not k.startswith("_")},
    }
    if args.calibration_backend == "parametric":
        meta = mode_payload.get("_meta", {})
        cal_payload["n_null"] = meta.get("n_null", args.n_null)
        cal_payload["null_batch_size"] = meta.get(
            "null_batch_size", args.null_batch_size
        )
        cal_payload["null_modes"] = meta.get("null_modes", [args.null_mode])
        parquet_map = mode_payload.get("_parquet", {})
    else:
        cal_payload["solver_null_ogs"] = args.solver_null_ogs
        cal_payload["solver_null_perms"] = args.solver_null_perms
        cal_payload["solver_null_scheme"] = args.solver_null_scheme
        cal_payload["solver_null_binning"] = args.solver_null_binning
        cal_payload["solver_presence_bins"] = args.solver_presence_bins
        cal_payload["solver_copy_bins"] = args.solver_copy_bins
        cal_payload["solver_reps_per_bin"] = args.solver_reps_per_bin
        cal_payload["solver_representative_min_raw_p"] = (
            args.solver_representative_min_raw_p
        )
        parquet_map = {}

    alias_map = {
        "presence": "presence",
        "presence_absence": "presence",
        "copy": "copynumber",
        "copynumber": "copynumber",
        "copy_number": "copynumber",
    }
    for key, payload in mode_payload.items():
        alias = alias_map.get(key)
        if alias:
            cal_payload[alias] = payload
    return cal_payload, parquet_map


def null_archive_payload(
    *,
    args,
    prep: dict,
    cal_payload: dict[str, object],
    parquet_map: dict,
) -> dict[str, object]:
    return {
        "calibration_backend": args.calibration_backend,
        "n_null": args.n_null if args.calibration_backend == "parametric" else None,
        "n_species": len(prep["phenotype"]),
        "batch_size": (
            args.null_batch_size if args.calibration_backend == "parametric" else None
        ),
        "null_modes": (
            cal_payload.get("null_modes")
            if args.calibration_backend == "parametric"
            else None
        ),
        "solver_null_ogs": (
            args.solver_null_ogs
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_perms": (
            args.solver_null_perms
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_scheme": (
            args.solver_null_scheme
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "solver_null_binning": (
            args.solver_null_binning
            if args.calibration_backend == "solver_permutation"
            else None
        ),
        "parquet": parquet_map,
    }


def calibration_output_paths(out_prefix: str) -> dict[str, Path | str]:
    """Return standard calibration artifact paths for an output prefix."""

    return {
        "genome_wide": Path(out_prefix + "_genome_wide_stats.csv"),
        "genome_wide_parquet": Path(out_prefix + "_genome_wide_stats.parquet"),
        "top_candidates": Path(out_prefix + "_top_candidates.csv"),
        "top_candidates_parquet": Path(out_prefix + "_top_candidates.parquet"),
        "calibrator": Path(out_prefix + "_calibrator.json"),
        "null_archive": out_prefix + "_null_z.npy",
        "provenance": out_prefix + "_provenance.json",
    }


def read_result_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet result table based on suffix."""

    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def write_calibration_artifacts(
    *,
    args,
    prep: dict,
    df: pd.DataFrame,
    top: pd.DataFrame,
    mode_payload: dict[str, dict],
    lam_hat: float,
) -> tuple[dict[str, Path | str], dict[str, object], dict]:
    """Write calibrated tables, calibrator JSON, and null archive."""

    paths = calibration_output_paths(args.out_prefix)
    df.to_csv(paths["genome_wide"], index=False)
    df.to_parquet(paths["genome_wide_parquet"], index=False)
    top.to_csv(paths["top_candidates"], index=False)
    top.to_parquet(paths["top_candidates_parquet"], index=False)
    cal_payload, parquet_map = build_calibrator_payload(
        args=args, prep=prep, mode_payload=mode_payload, lam_hat=lam_hat
    )
    Path(paths["calibrator"]).write_text(json.dumps(cal_payload, indent=2))
    np.save(
        paths["null_archive"],
        null_archive_payload(
            args=args, prep=prep, cal_payload=cal_payload, parquet_map=parquet_map
        ),
    )
    return paths, cal_payload, parquet_map


def calibration_provenance_outputs(paths: dict[str, Path | str]) -> list[Path | str]:
    """Return calibration artifacts that should be recorded in provenance."""
    return [
        paths["genome_wide"],
        paths["genome_wide_parquet"],
        paths["top_candidates"],
        paths["top_candidates_parquet"],
        paths["calibrator"],
        paths["null_archive"],
    ]


def solver_fit_provenance_outputs(out_null: Path | list[Path]) -> list[Path | str]:
    """Return solver-null fit artifacts that should be recorded in provenance."""
    outputs: list[Path | str] = []
    paths = out_null if isinstance(out_null, list) else [out_null]
    for path in paths:
        outputs.extend([path, str(path) + ".json"])
    if paths:
        manifest = paths[0].parent / "manifest.json"
        if manifest.exists():
            outputs.append(manifest)
    return outputs


def solver_fit_provenance_path(out_null: Path | list[Path], args) -> Path:
    if getattr(args, "solver_null_output_dir", None):
        return Path(args.solver_null_output_dir) / "solver_null_fit.provenance.json"
    first = out_null[0] if isinstance(out_null, list) else out_null
    return Path(str(first) + ".provenance.json")
