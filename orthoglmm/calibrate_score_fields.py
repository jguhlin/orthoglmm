"""Observed score-statistic augmentation for calibrated result tables."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from dataclasses import dataclass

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


@dataclass(frozen=True)
class _ScoreContext:
    species_list: list[str]
    wanted_pairs: set[tuple[str, str]]
    wanted_ids: set[str]
    x_pheno: np.ndarray
    covariates: np.ndarray | None
    weights: np.ndarray | None
    batch_size: int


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
    feature_matrix_paths_for_args: Callable[
        [argparse.Namespace], tuple[object, object]
    ],
    cached_solver_design: Callable[
        ..., tuple[np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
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

    context = _score_context(out, prep, args, species_list, cached_solver_design)
    observed = _collect_observed_scores(
        args=args,
        context=context,
        iter_predictor_batches=iter_predictor_batches,
        mode_responses_for_predictor=mode_responses_for_predictor,
        solve_reverse_score_batch_fn=solve_reverse_score_batch_fn,
    )
    return _append_observed_score_columns(out, observed)


def _score_context(
    out: pd.DataFrame,
    prep: dict,
    args: argparse.Namespace,
    species_list: list[str],
    cached_solver_design: Callable[
        ..., tuple[np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
) -> _ScoreContext:
    wanted_pairs = _wanted_score_pairs(out)
    x_pheno, covariates, weights = cached_solver_design(
        prep=prep,
        phenotype=np.asarray(prep["phenotype"], float),
        neff_threshold=args.neff_threshold,
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        solver_backend="reverse_score",
        max_pql_dim=getattr(args, "max_pql_dim", 512),
    )
    return _ScoreContext(
        species_list=list(species_list),
        wanted_pairs=wanted_pairs,
        wanted_ids={og_id for og_id, _mode in wanted_pairs},
        x_pheno=x_pheno,
        covariates=covariates,
        weights=weights,
        batch_size=max(1, int(getattr(args, "pval_adds_batch_size", 20000))),
    )


def _wanted_score_pairs(out: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(row.orthogroup_id), str(row.test_mode))
        for row in out[["orthogroup_id", "test_mode"]].itertuples(index=False)
    }


def _collect_observed_scores(
    *,
    args: argparse.Namespace,
    context: _ScoreContext,
    iter_predictor_batches: Callable[..., Iterable[list[tuple[str, object]]]],
    mode_responses_for_predictor: Callable[..., dict[str, tuple[np.ndarray, str]]],
    solve_reverse_score_batch_fn: Callable[..., list[dict]],
) -> dict[tuple[str, str], dict[str, object]]:
    observed: dict[tuple[str, str], dict[str, object]] = {}
    for predictor_batch in iter_predictor_batches(
        args,
        context.species_list,
        context.wanted_ids,
        batch_size=context.batch_size,
    ):
        for mode_name, rows in _score_rows_by_mode(
            predictor_batch,
            args,
            context.wanted_pairs,
            mode_responses_for_predictor,
        ).items():
            observed.update(
                _solve_score_rows(
                    mode_name,
                    rows,
                    args,
                    context,
                    solve_reverse_score_batch_fn,
                )
            )
    return observed


def _score_rows_by_mode(
    predictor_batch: list[tuple[str, object]],
    args: argparse.Namespace,
    wanted_pairs: set[tuple[str, str]],
    mode_responses_for_predictor: Callable[..., dict[str, tuple[np.ndarray, str]]],
) -> dict[str, list[tuple[str, np.ndarray, str]]]:
    by_mode: dict[str, list[tuple[str, np.ndarray, str]]] = {}
    for og_id, predictor in predictor_batch:
        for mode_name, (response, family) in mode_responses_for_predictor(
            og_id, predictor, args
        ).items():
            if (og_id, mode_name) in wanted_pairs:
                by_mode.setdefault(mode_name, []).append(
                    (og_id, np.asarray(response, float), family)
                )
    return by_mode


def _solve_score_rows(
    mode_name: str,
    rows: list[tuple[str, np.ndarray, str]],
    args: argparse.Namespace,
    context: _ScoreContext,
    solve_reverse_score_batch_fn: Callable[..., list[dict]],
) -> dict[tuple[str, str], dict[str, object]]:
    try:
        results = _run_score_batch(rows, args, context, solve_reverse_score_batch_fn)
    except Exception as exc:
        return _score_batch_error_rows(mode_name, rows, exc)
    return {
        (og_id, mode_name): _score_observation_from_result(res)
        for (og_id, _response, _family), res in zip(rows, results)
    }


def _run_score_batch(
    rows: list[tuple[str, np.ndarray, str]],
    args: argparse.Namespace,
    context: _ScoreContext,
    solve_reverse_score_batch_fn: Callable[..., list[dict]],
) -> list[dict]:
    return solve_reverse_score_batch_fn(
        context.x_pheno,
        np.vstack([row[1] for row in rows]),
        covariates=context.covariates,
        sample_weight=context.weights,
        ridge_lambda=args.ridge_lambda,
        trait_family="auto",
        feature_families=[row[2] for row in rows],
    )


def _score_batch_error_rows(
    mode_name: str, rows: list[tuple[str, np.ndarray, str]], exc: Exception
) -> dict[tuple[str, str], dict[str, object]]:
    return {
        (og_id, mode_name): {"score_status": f"error:{type(exc).__name__}"}
        for og_id, _response, _family in rows
    }


def _score_observation_from_result(res: dict) -> dict[str, object]:
    z_val = float(res.get("z_beta", np.nan))
    return {
        "score_beta": res.get("beta", np.nan),
        "score_se": res.get("se_beta", np.nan),
        "score_z": z_val,
        "score_p_asymptotic": res.get("p_value", np.nan),
        "score_p_spa": res.get("score_p_spa", np.nan),
        "score_spa_status": res.get("score_spa_status", "not_computed"),
        "score_spa_iterations": res.get("score_spa_iterations", 0),
        "score_status": _score_status_from_result(res, z_val),
    }


def _score_status_from_result(res: dict, z_val: float) -> str:
    if bool(res.get("success")) and np.isfinite(z_val):
        return "ok"
    return str(res.get("solver_condition", "failed"))
