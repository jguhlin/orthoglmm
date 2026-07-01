"""Result-table normalization helpers for calibration outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.calibrate_io import expand_paths, file_sha256
from orthoglmm.provenance import hash_jsonable


def safe_numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def result_testable_mask(df: pd.DataFrame) -> pd.Series:
    if "testable" not in df.columns:
        z_score = safe_numeric_series(df, "z_score")
        if "wald_p" in df.columns or "p_value" in df.columns:
            p_value = (
                safe_numeric_series(df, "wald_p")
                if "wald_p" in df.columns
                else safe_numeric_series(df, "p_value")
            )
            return pd.Series(
                np.isfinite(z_score) & np.isfinite(p_value), index=df.index
            )
        return pd.Series(np.isfinite(z_score), index=df.index)
    values = df["testable"]
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        return (numeric.fillna(0) != 0).astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "t", "yes", "y"})


def effect_direction_series(effect: pd.Series, z_score: pd.Series) -> pd.Series:
    basis = effect.where(np.isfinite(effect), z_score)
    return pd.Series(
        np.select(
            [basis > 0, basis < 0, basis == 0],
            ["enriched", "depleted", "neutral"],
            default="unknown",
        ),
        index=effect.index,
    )


def orthoglmm_version() -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("orthoglmm")
    except PackageNotFoundError:
        return None


def _array_sha256(values: np.ndarray) -> str:
    import hashlib

    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.dtype.str.encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def optional_numeric_array_hash(value: object) -> str:
    if value is None:
        return ""
    arr = np.asarray(value)
    if arr.size == 0:
        return "empty"
    return _array_sha256(arr)


def path_hash_payload(paths: list[Path]) -> list[dict[str, str | None]]:
    return [
        {"path": str(path), "sha256": file_sha256(path) if path.exists() else None}
        for path in sorted(paths, key=lambda p: str(p))
    ]


def calibration_settings_payload(args) -> dict[str, object]:
    return {
        "calibration_backend": args.calibration_backend,
        "n_null": getattr(args, "n_null", None),
        "null_batch_size": getattr(args, "null_batch_size", None),
        "null_mode": getattr(args, "null_mode", None),
        "null_mix": getattr(args, "null_mix", None),
        "rho_blend": getattr(args, "rho_blend", None),
        "auto_rho": getattr(args, "auto_rho", None),
        "solver_null_task": getattr(args, "solver_null_task", None),
        "solver_null_scheme": getattr(args, "solver_null_scheme", None),
        "solver_null_binning": getattr(args, "solver_null_binning", None),
        "solver_null_ogs": getattr(args, "solver_null_ogs", None),
        "solver_null_perms": getattr(args, "solver_null_perms", None),
        "solver_null_min_pool": getattr(args, "solver_null_min_pool", None),
        "solver_presence_bins": getattr(args, "solver_presence_bins", None),
        "solver_copy_bins": getattr(args, "solver_copy_bins", None),
        "solver_reps_per_bin": getattr(args, "solver_reps_per_bin", None),
        "solver_representative_min_raw_p": getattr(
            args, "solver_representative_min_raw_p", None
        ),
        "add_pval_fields": bool(getattr(args, "add_pval_fields", False)),
        "pval_adds_batch_size": getattr(args, "pval_adds_batch_size", None),
        "ridge_lambda": getattr(args, "ridge_lambda", None),
        "neff_threshold": getattr(args, "neff_threshold", None),
        "pad_length": getattr(args, "pad_length", None),
        "seed": getattr(args, "seed", None),
    }


def calibration_feature_paths(args) -> list[Path]:
    if getattr(args, "feature_matrix", None):
        feature_paths = [Path(args.feature_matrix)]
        if getattr(args, "feature_metadata", None):
            feature_paths.append(Path(args.feature_metadata))
        return feature_paths
    for attr in ["count_matrix", "solver_meta", "gene_tree_list"]:
        value = getattr(args, attr, None)
        if value:
            return [Path(value)]
    if getattr(args, "gene_tree_glob", None):
        return expand_paths([args.gene_tree_glob])
    return []


def optional_path_hash(paths: list[Path]) -> str:
    return hash_jsonable(path_hash_payload(paths)) if paths else ""


def calibration_result_provenance_fields(args, prep: dict) -> dict[str, object]:
    solver_inputs = expand_paths(getattr(args, "solver_null_input", None) or [])
    feature_paths = calibration_feature_paths(args)
    phenotype = np.asarray(prep.get("phenotype", []), dtype=float)
    return {
        "settings_hash": hash_jsonable(calibration_settings_payload(args)),
        "task_manifest_hash": optional_path_hash(solver_inputs),
        "tree_hash": optional_numeric_array_hash(prep.get("phylo_cov")),
        "trait_hash": optional_numeric_array_hash(phenotype),
        "covariate_hash": optional_numeric_array_hash(prep.get("covariates")),
        "species_mask_hash": optional_numeric_array_hash(np.isfinite(phenotype)),
        "feature_matrix_hash": optional_path_hash(feature_paths),
        "n_chunks": int(getattr(args, "solver_null_n_chunks", 1)),
        "chunk_index": "",
        "worker_count": int(getattr(args, "solver_null_workers", 1)),
        "resume_used": bool(getattr(args, "resume", False)),
        "dedup_enabled": bool(getattr(args, "solver_null_dedup", True)),
        "orthoglmm_version": orthoglmm_version() or "",
    }


def calibration_status_series(args, df: pd.DataFrame) -> pd.Series:
    if args.calibration_backend == "parametric":
        return pd.Series("diagnostic_only", index=df.index)
    p_cal = safe_numeric_series(df, "p_val_calibrated")
    pool = safe_numeric_series(df, "calibration_null_pool_size")
    bins = (
        df["calibration_bin"].astype(str)
        if "calibration_bin" in df.columns
        else pd.Series("", index=df.index)
    )
    testable = result_testable_mask(df)
    status = pd.Series("ok", index=df.index)
    status.loc[bins.str.contains("global_fallback", na=False)] = "global_fallback"
    status.loc[bins.str.contains("unavailable", na=False)] = "unavailable"
    status.loc[testable & ((pool <= 0) | ~np.isfinite(p_cal))] = "failed"
    status.loc[~testable] = "not_testable"
    return status


def standardize_v1_result_columns(df: pd.DataFrame, *, args, prep: dict) -> pd.DataFrame:
    out = df.copy()
    beta = safe_numeric_series(out, "beta")
    z_score = safe_numeric_series(out, "z_score")
    ensure_v1_identity_columns(out, args=args, beta=beta, z_score=z_score)
    ensure_v1_trait_and_null_counts(out, args=args, prep=prep)
    ensure_v1_calibration_columns(out, args=args)
    ensure_v1_solver_status_columns(out, args=args, z_score=z_score)
    ensure_v1_firth_columns(out, beta=beta)
    ensure_v1_score_columns(out)
    ensure_v1_rank_columns(out)
    provenance_fields = calibration_result_provenance_fields(args, prep)
    for key, value in provenance_fields.items():
        out[key] = value
    out["species_mask_id"] = out["species_mask_hash"]
    return out


def ensure_v1_identity_columns(
    out: pd.DataFrame,
    *,
    args,
    beta: pd.Series,
    z_score: pd.Series,
) -> None:
    _ensure_missing_columns(
        out,
        {
            "feature_id": out.get("orthogroup_id", pd.Series("", index=out.index)),
            "feature_type": "orthogroup",
            "trait": getattr(args, "trait_name", None) or "",
            "model_family": model_family_series(out),
            "effect": beta,
            "direction": lambda: effect_direction_series(
                safe_numeric_series(out, "effect"), z_score
            ),
            "wald_p": lambda: safe_numeric_series(out, "p_value"),
        },
    )
    out["empirical_p"] = out["p_val_calibrated"]
    out["empirical_q"] = out["fdr"]


def _ensure_missing_columns(out: pd.DataFrame, defaults: dict[str, object]) -> None:
    for column, value in defaults.items():
        if column not in out.columns:
            out[column] = value() if callable(value) else value


def model_family_series(out: pd.DataFrame) -> pd.Series:
    mode = (
        out["test_mode"].astype(str)
        if "test_mode" in out.columns
        else pd.Series("", index=out.index)
    )
    return pd.Series(
        np.select(
            [
                mode.str.contains("presence", case=False, na=False),
                mode.str.contains(
                    "copy|count|number|duplication|xenolog", case=False, na=False
                ),
            ],
            ["bernoulli", "poisson"],
            default="unknown",
        ),
        index=out.index,
    )


def ensure_v1_trait_and_null_counts(out: pd.DataFrame, *, args, prep: dict) -> None:
    if "n_species" not in out.columns:
        out["n_species"] = int(len(np.asarray(prep.get("phenotype", []))))
    phenotype = np.asarray(prep.get("phenotype", []), dtype=float)
    finite_pheno = phenotype[np.isfinite(phenotype)]
    if "n_trait_positive" not in out.columns:
        out["n_trait_positive"] = int(np.sum(finite_pheno > 0.5))
    if "n_trait_negative" not in out.columns:
        out["n_trait_negative"] = int(np.sum(finite_pheno <= 0.5))
    for col in ["feature_prevalence", "copy_number_mean", "copy_number_variance"]:
        if col not in out.columns:
            out[col] = np.nan
    if "calibration_null_pool_size" in out.columns:
        out["n_null_replicates"] = out["calibration_null_pool_size"]
    else:
        out["n_null_replicates"] = (
            int(getattr(args, "n_null", 0))
            if args.calibration_backend == "parametric"
            else 0
        )
    null_pool = safe_numeric_series(out, "n_null_replicates")
    out["empirical_p_floor"] = np.where(
        np.isfinite(null_pool) & (null_pool >= 0.0),
        1.0 / (np.floor(null_pool) + 1.0),
        np.nan,
    )
    empirical_p = safe_numeric_series(out, "empirical_p")
    out["empirical_p_floor_censored"] = (
        np.isfinite(empirical_p)
        & np.isfinite(out["empirical_p_floor"])
        & (empirical_p <= out["empirical_p_floor"] * (1.0 + 1e-12))
    )


def ensure_v1_calibration_columns(out: pd.DataFrame, *, args) -> None:
    out["calibration_mode"] = args.calibration_backend
    out["calibration_status"] = calibration_status_series(args, out)
    if "convergence_status" not in out.columns:
        if "converged" in out.columns:
            converged = out["converged"]
            out["convergence_status"] = np.where(
                converged.eq(True),
                "converged",
                np.where(converged.eq(False), "warning", "unknown"),
            )
        else:
            out["convergence_status"] = "unknown"
    if "signature_id" not in out.columns:
        out["signature_id"] = pd.NA
    if "signature_member_count" not in out.columns:
        out["signature_member_count"] = 1
    out["dedup_signature"] = out["signature_id"].notna()


def ensure_v1_solver_status_columns(
    out: pd.DataFrame,
    *,
    args,
    z_score: pd.Series,
) -> None:
    testable_default = np.isfinite(safe_numeric_series(out, "wald_p")) & np.isfinite(
        z_score
    )
    if "testable" not in out.columns:
        out["testable"] = testable_default
    if "too_rare" not in out.columns:
        out["too_rare"] = False
    if "nearly_fixed" not in out.columns:
        out["nearly_fixed"] = False
    if "low_effective_sample" not in out.columns:
        n_eff = safe_numeric_series(out, "n_eff")
        out["low_effective_sample"] = np.isfinite(n_eff) & (
            n_eff < float(getattr(args, "neff_threshold", 15.0))
        )
    if "high_missingness" not in out.columns:
        out["high_missingness"] = False
    out["calibration_failed"] = out["calibration_status"].isin(
        ["failed", "unavailable"]
    )
    if "solver_failed" not in out.columns:
        out["solver_failed"] = ~testable_default
    if "convergence_warning" not in out.columns:
        out["convergence_warning"] = out["convergence_status"].eq("warning")


def ensure_v1_firth_columns(out: pd.DataFrame, *, beta: pd.Series) -> None:
    solver_method = (
        out["solver_method"].astype(str)
        if "solver_method" in out.columns
        else pd.Series("", index=out.index)
    )
    if "firth_status" not in out.columns:
        out["firth_status"] = np.where(
            solver_method.eq("firth"), "firth_refit", "not_applied"
        )
    if "firth_p" not in out.columns:
        out["firth_p"] = np.where(
            out["firth_status"].eq("firth_refit"),
            safe_numeric_series(out, "wald_p"),
            np.nan,
        )
    if "firth_beta" not in out.columns:
        out["firth_beta"] = np.where(
            out["firth_status"].eq("firth_refit"), beta, np.nan
        )


def ensure_v1_score_columns(out: pd.DataFrame) -> None:
    if "score_p_spa" not in out.columns:
        out["score_p_spa"] = np.nan
    if "score_spa_status" not in out.columns:
        out["score_spa_status"] = "not_computed"
    if "score_spa_iterations" not in out.columns:
        out["score_spa_iterations"] = np.nan


def rank_by_mode(
    out: pd.DataFrame, source_col: str, output_col: str, *, ascending: bool
) -> None:
    if output_col in out.columns:
        return
    values = safe_numeric_series(out, source_col)
    if not ascending:
        values = values.abs()
    out[output_col] = (
        values.groupby(out["test_mode"])
        .rank(method="first", ascending=ascending, na_option="bottom")
        .astype("Int64")
    )


def ensure_v1_rank_columns(out: pd.DataFrame) -> None:
    rank_by_mode(out, "z_score", "rank_abs_z", ascending=False)
    rank_by_mode(out, "score_p_asymptotic", "rank_score_p_asymptotic", ascending=True)
    rank_by_mode(out, "score_p_spa", "rank_score_p_spa", ascending=True)
    rank_by_mode(out, "score_p_empirical", "rank_score_p_empirical", ascending=True)
    rank_by_mode(out, "p_tail_extrapolated", "rank_tail_extrapolated", ascending=True)
    if "rank_empirical_then_abs_z" not in out.columns:
        rank_series = pd.Series(pd.NA, index=out.index, dtype="Int64")
        q_rank = safe_numeric_series(out, "empirical_q")
        p_rank = safe_numeric_series(out, "p_value_calibrated")
        abs_z_rank = safe_numeric_series(out, "z_score").abs()
        sort_frame = pd.DataFrame(
            {
                "test_mode": out["test_mode"],
                "q": q_rank,
                "p": p_rank,
                "neg_abs_z": -abs_z_rank,
                "orthogroup_id": out.get(
                    "orthogroup_id", pd.Series("", index=out.index)
                ).astype(str),
                "index": out.index,
            }
        )
        for _mode, sub in sort_frame.groupby("test_mode", sort=False):
            ordered = sub.sort_values(
                ["q", "p", "neg_abs_z", "orthogroup_id", "index"],
                na_position="last",
            )
            rank_series.loc[ordered["index"].to_numpy()] = np.arange(
                1, len(ordered) + 1
            )
        out["rank_empirical_then_abs_z"] = rank_series
