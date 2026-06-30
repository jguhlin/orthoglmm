"""Observed score-statistic augmentation for calibrated result tables."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd


_SCORE_NUMERIC_COLUMNS = [
    "score_beta",
    "score_se",
    "score_z",
    "score_p_asymptotic",
    "score_p_spa",
    "score_spa_iterations",
]


def _has_feature_source(args: argparse.Namespace, feature_matrix: object) -> bool:
    return bool(
        feature_matrix
        or getattr(args, "count_matrix", None)
        or getattr(args, "matrix_cache", None)
        or getattr(args, "gene_tree_list", None)
        or getattr(args, "gene_tree_glob", None)
    )


def _append_observed_score_columns(
    out: pd.DataFrame, observed: dict[tuple[str, str], dict[str, object]]
) -> pd.DataFrame:
    keys = list(zip(out["orthogroup_id"].astype(str), out["test_mode"].astype(str)))
    for col in _SCORE_NUMERIC_COLUMNS:
        out[col] = [observed.get(key, {}).get(col, np.nan) for key in keys]
    out["score_status"] = [
        observed.get(key, {}).get("score_status", "feature_missing") for key in keys
    ]
    out["score_spa_status"] = [
        observed.get(key, {}).get("score_spa_status", "feature_missing") for key in keys
    ]
    return out


def add_observed_score_fields(
    out: pd.DataFrame,
    *,
    prep: dict,
    args: argparse.Namespace,
    feature_matrix_paths_for_args: Callable[[argparse.Namespace], tuple[object, object]],
    cached_solver_design: Callable[..., tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
    iter_predictor_batches: Callable[..., Iterable[list[tuple[str, object]]]],
    mode_responses_for_predictor: Callable[..., dict[str, tuple[np.ndarray, str]]],
    solve_reverse_score_batch_fn: Callable[..., list[dict]],
) -> pd.DataFrame:
    species_list = prep.get("species_list")
    if not species_list or "orthogroup_id" not in out.columns:
        out["score_status"] = "feature_source_missing"
        return out
    feature_matrix, _feature_metadata = feature_matrix_paths_for_args(args)
    if not _has_feature_source(args, feature_matrix):
        out["score_status"] = "feature_source_missing"
        return out

    wanted_pairs = {
        (str(row.orthogroup_id), str(row.test_mode))
        for row in out[["orthogroup_id", "test_mode"]].itertuples(index=False)
    }
    wanted_ids = {og_id for og_id, _mode in wanted_pairs}
    observed: dict[tuple[str, str], dict[str, object]] = {}
    x_pheno, covs, weights = cached_solver_design(
        prep=prep,
        phenotype=np.asarray(prep["phenotype"], float),
        neff_threshold=args.neff_threshold,
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        solver_backend="reverse_score",
        max_pql_dim=getattr(args, "max_pql_dim", 512),
    )

    batch_size = max(1, int(getattr(args, "pval_adds_batch_size", 20000)))
    for predictor_batch in iter_predictor_batches(
        args, species_list, wanted_ids, batch_size=batch_size
    ):
        by_mode: dict[str, list[tuple[str, np.ndarray, str]]] = {}
        for og_id, predictor in predictor_batch:
            for mode_name, (response, family) in mode_responses_for_predictor(
                og_id, predictor, args
            ).items():
                if (og_id, mode_name) in wanted_pairs:
                    by_mode.setdefault(mode_name, []).append(
                        (og_id, np.asarray(response, float), family)
                    )
        for mode_name, rows in by_mode.items():
            features = np.vstack([row[1] for row in rows])
            families = [row[2] for row in rows]
            try:
                results = solve_reverse_score_batch_fn(
                    x_pheno,
                    features,
                    covariates=covs,
                    sample_weight=weights,
                    ridge_lambda=args.ridge_lambda,
                    trait_family="auto",
                    feature_families=families,
                )
            except Exception as exc:
                for og_id, _response, _family in rows:
                    observed[(og_id, mode_name)] = {
                        "score_status": f"error:{type(exc).__name__}"
                    }
                continue
            for (og_id, _response, _family), res in zip(rows, results):
                z_val = float(res.get("z_beta", np.nan))
                observed[(og_id, mode_name)] = {
                    "score_beta": res.get("beta", np.nan),
                    "score_se": res.get("se_beta", np.nan),
                    "score_z": z_val,
                    "score_p_asymptotic": res.get("p_value", np.nan),
                    "score_p_spa": res.get("score_p_spa", np.nan),
                    "score_spa_status": res.get("score_spa_status", "not_computed"),
                    "score_spa_iterations": res.get("score_spa_iterations", 0),
                    "score_status": (
                        "ok"
                        if bool(res.get("success")) and np.isfinite(z_val)
                        else str(res.get("solver_condition", "failed"))
                    ),
                }

    return _append_observed_score_columns(out, observed)
