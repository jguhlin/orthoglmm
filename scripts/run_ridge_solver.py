"""Run the JAX ridge solver across gene trees for a single trait.

Input: prep NPZ bundle from prepare_data.py and a glob of gene trees.
Output: genome-wide stats CSV with raw z/beta/SE per test_mode (presence, copynumber).
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
import json
import queue
import sys
import threading
import time

import numpy as np
import dendropy
import pandas as pd

from orthoglmm.pipeline_io import (
    load_count_matrix,
    load_prep_bundle,
    matrix_to_predictors,
    validate_prep_bundle,
)
from orthoglmm.feature_matrix import (
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
    mode_specs_for_feature,
    write_feature_bundle,
)
from orthoglmm.matrix_store import MatrixStore, build_matrix_cache
from orthoglmm.orthofinder_features import load_orthofinder_features
from orthoglmm.predictors import generate_predictors_from_tree
from orthoglmm.provenance import write_provenance
from orthoglmm.solver_robust import solve_glmm_robust
from orthoglmm.solver_screen import solve_reverse_score, solve_reverse_score_batch
from orthoglmm.solver_types import SolverOptions
from orthoglmm.solver_utils import assemble_design_matrix, find_optimal_rho


def _use_pc_fallback(
    prep: dict,
    neff_threshold: float,
    *,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
) -> bool:
    """Decide whether to switch to PC covariates based on effective sample size."""

    pcs = prep.get("pc_covariates", None)
    if pcs is None or pcs.size <= 0:
        return False
    if str(solver_backend) in {"pc_ridge", "pc_score", "reverse_score"}:
        return True
    if str(solver_backend) == "auto" and int(max_pql_dim) > 0:
        n = len(prep.get("phenotype", []))
        if n + 3 + int(getattr(pcs, "shape", [0, 0])[1]) > int(max_pql_dim):
            return True
    return bool(
        pcs is not None and pcs.size > 0 and prep.get("n_eff", np.nan) < neff_threshold
    )


def write_checkpoint(rows: list[dict], checkpoint_path: Path) -> None:
    """Atomically write checkpoint rows to avoid readers seeing partial files."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.tmp-{threading.get_ident()}"
    )
    try:
        pd.DataFrame(rows).to_csv(tmp_path, index=False)
        tmp_path.replace(checkpoint_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class AsyncProgressLogger:
    """Best-effort nonblocking progress logger for solver loops."""

    def __init__(self, *, maxsize: int = 512, printer=print):
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._printer = printer
        self._thread = threading.Thread(target=self._log_writer, daemon=True)
        self.write_errors: list[str] = []

    def _log_writer(self) -> None:
        while True:
            msg = self._queue.get()
            if msg is None:
                break
            try:
                self._printer(msg)
            except Exception as exc:  # pragma: no cover - defensive progress I/O
                self.write_errors.append(str(exc))

    def start(self) -> "AsyncProgressLogger":
        self._thread.start()
        return self

    def put(self, msg: str) -> bool:
        try:
            self._queue.put_nowait(msg)
        except queue.Full:
            return False
        return True

    def close(self, *, timeout: float = 10.0) -> None:
        self._queue.put(None)
        self._thread.join(timeout=timeout)


def slice_family_chunk(
    family_ids: list[str], counts: np.ndarray, chunk_index: int, n_chunks: int
) -> tuple[list[str], np.ndarray, int, int]:
    """Return the family/count slice assigned to a chunk."""

    n_families = len(family_ids)
    if n_chunks <= 1:
        return family_ids, counts, 0, n_families
    chunk_size = (n_families + n_chunks - 1) // n_chunks
    start = chunk_index * chunk_size
    end = min(start + chunk_size, n_families)
    return family_ids[start:end], counts[start:end], start, end


def tree_paths_from_args(args: argparse.Namespace) -> list[Path]:
    """Resolve gene tree paths from --gene-tree-list or --gene-tree-glob."""

    if args.gene_tree_list:
        with open(args.gene_tree_list, "r", encoding="utf-8") as fh:
            entries = [line.strip() for line in fh if line.strip()]
        tree_paths = [Path(entry) for entry in entries]
    else:
        tree_paths = sorted([Path(p) for p in glob.glob(args.gene_tree_glob)])
    if not tree_paths:
        raise ValueError(
            "No gene tree files found. Check --gene-tree-glob/--gene-tree-list inputs."
        )
    return tree_paths


def write_solver_outputs(df: pd.DataFrame, out_csv: Path, out_format: str) -> list[str]:
    """Write solver results in the requested format and return output paths."""

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if out_format in ("csv", "both"):
        df.to_csv(out_csv, index=False)
        written.append(str(out_csv))
    if out_format in ("parquet", "both"):
        pq_path = (
            out_csv if out_csv.suffix == ".parquet" else out_csv.with_suffix(".parquet")
        )
        df.to_parquet(pq_path, index=False)
        written.append(str(pq_path))
    return written


class StreamingResultWriter:
    """Bounded-memory writer for matrix scan result rows."""

    def __init__(
        self, out_csv: Path, out_format: str, *, batch_size: int = 50000
    ) -> None:
        self.out_csv = Path(out_csv)
        self.out_format = str(out_format)
        self.batch_size = max(1, int(batch_size))
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self._csv_tmp = self.out_csv.with_name(f".{self.out_csv.name}.tmp")
        self._pq_path = (
            self.out_csv
            if self.out_csv.suffix == ".parquet"
            else self.out_csv.with_suffix(".parquet")
        )
        self._pq_tmp = self._pq_path.with_name(f".{self._pq_path.name}.tmp")
        self._pq_parts_dir = self._pq_path.with_name(f".{self._pq_path.stem}.parts.tmp")
        self._buffer: list[dict] = []
        self._columns: list[str] = []
        self._csv_rows = 0
        self._pq_parts: list[Path] = []
        self.rows_written = 0
        for path in (self._csv_tmp, self._pq_tmp):
            if path.exists():
                path.unlink()
        if self._pq_parts_dir.exists():
            for part in self._pq_parts_dir.glob("part-*.parquet"):
                part.unlink()
            self._pq_parts_dir.rmdir()

    @property
    def enabled(self) -> bool:
        return self.out_format in {"csv", "parquet", "both"}

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        self._buffer.extend(rows)
        self.rows_written += len(rows)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def _ensure_columns(self, rows: list[dict]) -> None:
        new_cols = [
            str(col)
            for row in rows
            for col in row.keys()
            if str(col) not in self._columns
        ]
        if not new_cols:
            return
        self._columns.extend(dict.fromkeys(new_cols))
        if self._csv_rows and self.out_format in {"csv", "both"}:
            rewritten = self._csv_tmp.with_name(f".{self._csv_tmp.name}.rewrite")
            old_cols = [col for col in self._columns if col not in new_cols]
            with (
                self._csv_tmp.open("r", newline="", encoding="utf-8") as src,
                rewritten.open("w", newline="", encoding="utf-8") as dst,
            ):
                reader = csv.DictReader(src)
                writer = csv.DictWriter(dst, fieldnames=self._columns)
                writer.writeheader()
                for row in reader:
                    writer.writerow({col: row.get(col, "") for col in self._columns})
            rewritten.replace(self._csv_tmp)

    def flush(self) -> None:
        if not self._buffer:
            return
        rows = self._buffer
        self._buffer = []
        self._ensure_columns(rows)
        frame = pd.DataFrame(rows)
        if self._columns:
            frame = frame.reindex(columns=self._columns)
        if self.out_format in {"csv", "both"}:
            frame.to_csv(
                self._csv_tmp,
                index=False,
                mode="a" if self._csv_rows else "w",
                header=not self._csv_rows,
            )
            self._csv_rows += len(frame)
        if self.out_format in {"parquet", "both"}:
            self._pq_parts_dir.mkdir(parents=True, exist_ok=True)
            part = self._pq_parts_dir / f"part-{len(self._pq_parts):05d}.parquet"
            frame.to_parquet(part, index=False)
            self._pq_parts.append(part)

    def close(self) -> list[str]:
        self.flush()
        written: list[str] = []
        if self.out_format in {"csv", "both"}:
            if self._csv_tmp.exists():
                self._csv_tmp.replace(self.out_csv)
            else:
                pd.DataFrame(columns=self._columns).to_csv(self.out_csv, index=False)
            written.append(str(self.out_csv))
        if self.out_format in {"parquet", "both"}:
            if self._pq_parts:
                frames = [pd.read_parquet(part) for part in self._pq_parts]
                pd.concat(frames, ignore_index=True).reindex(
                    columns=self._columns
                ).to_parquet(self._pq_tmp, index=False)
            else:
                pd.DataFrame(columns=self._columns).to_parquet(
                    self._pq_tmp, index=False
                )
            self._pq_tmp.replace(self._pq_path)
            written.append(str(self._pq_path))
            if self._pq_parts_dir.exists():
                for part in self._pq_parts_dir.glob("part-*.parquet"):
                    part.unlink()
                self._pq_parts_dir.rmdir()
        return written


def build_solver_meta(
    tree_paths: list[Path], n_families: int, args: argparse.Namespace, rho: float
) -> dict:
    meta = {
        "gene_trees": len(tree_paths),
        "families_matrix": int(n_families),
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "rho_blend": rho,
        "auto_rho": args.auto_rho,
    }
    if hasattr(args, "solver_backend"):
        meta["solver_backend"] = getattr(args, "solver_backend", "auto")
        meta["max_pql_dim"] = int(getattr(args, "max_pql_dim", 512))
        meta["pql_iterations"] = int(getattr(args, "pql_iterations", 3))
        meta["solver_maxiter"] = int(getattr(args, "solver_maxiter", 1000))
        meta["firth_policy"] = str(getattr(args, "firth_policy", "always"))
        meta["firth_max_iter"] = int(getattr(args, "firth_max_iter", 25))
        meta["firth_tol"] = float(getattr(args, "firth_tol", 1e-5))
        if _is_screen_backend(getattr(args, "solver_backend", "auto")):
            meta["screen_batch_size"] = int(getattr(args, "screen_batch_size", 200))
    if getattr(args, "_feature_matrix_load_mode", None):
        meta["feature_matrix_load_mode"] = args._feature_matrix_load_mode
        meta["feature_matrix_read_chunksize"] = int(
            getattr(args, "feature_matrix_read_chunksize", 20000)
        )
    if getattr(args, "_matrix_store_mode", None):
        meta["matrix_store_mode"] = args._matrix_store_mode
        meta["matrix_read_batch_size"] = int(
            getattr(args, "matrix_read_batch_size", 20000)
        )
        if getattr(args, "matrix_cache", None):
            meta["matrix_cache"] = args.matrix_cache
        meta["matrix_cache_layout"] = getattr(args, "matrix_cache_layout", "dense")
    return meta


def solver_input_paths(args: argparse.Namespace) -> list[str | Path]:
    input_paths: list[str | Path] = [args.prep_npz]
    if args.count_matrix:
        input_paths.append(args.count_matrix)
    elif getattr(args, "feature_matrix", None):
        input_paths.append(args.feature_matrix)
        if getattr(args, "feature_metadata", None):
            input_paths.append(args.feature_metadata)
    elif getattr(args, "orthofinder_results", None):
        input_paths.append(args.orthofinder_results)
    elif args.gene_tree_list:
        input_paths.append(args.gene_tree_list)
    else:
        input_paths.append(args.gene_tree_glob)
    return input_paths


def _solver_covariates_and_weights(
    prep: dict, use_pc: bool, solver_backend: str = "auto"
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return fixed covariates and bridge weights for the selected solver path."""

    pcs = prep.get("pc_covariates", None)
    base_covs = prep.get("covariates")
    if str(solver_backend) in {"pc_score", "reverse_score"}:
        if pcs is not None and getattr(pcs, "size", 0) > 0:
            extra_covs = pcs if base_covs is None else np.column_stack([base_covs, pcs])
        else:
            extra_covs = base_covs
        return extra_covs, None

    extra_covs = pcs if use_pc else base_covs
    if use_pc and base_covs is not None:
        extra_covs = np.column_stack([base_covs, pcs])
    weights_used = None if use_pc else prep.get("bridge_weights")
    return extra_covs, weights_used


def _is_screen_backend(solver_backend: str) -> bool:
    return str(solver_backend) in {"reverse_score", "pc_score"}


_EXACT_RESPONSE_RESULT_CACHE: dict[tuple[object, ...], tuple[dict, dict]] = {}


def _exact_response_cache_key(
    *,
    y_vec: np.ndarray,
    prep: dict,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str,
    max_pql_dim: int,
    pql_iterations: int,
    solver_maxiter: int,
    firth_policy: str,
    firth_max_iter: int,
    firth_tol: float,
) -> tuple[object, ...]:
    y_arr = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    return (
        y_arr.shape,
        y_arr.tobytes(),
        id(prep.get("phenotype")),
        id(prep.get("phylo_cov")),
        id(prep.get("busco")),
        id(prep.get("covariates")),
        id(prep.get("pc_covariates")),
        id(prep.get("bridge_weights")),
        str(family),
        round(float(ridge_lambda), 12),
        round(float(neff_threshold), 12),
        round(float(rho), 12),
        int(pad_target),
        bool(use_pc),
        str(solver_backend),
        int(max_pql_dim),
        int(pql_iterations),
        int(solver_maxiter),
        str(firth_policy),
        int(firth_max_iter),
        round(float(firth_tol), 12),
    )


def _solver_pad_target(prep: dict, pad_length: int | None) -> int:
    """Resolve JAX pad length while keeping shape stable by default."""

    if pad_length and pad_length > 0:
        return int(pad_length)
    return int(len(prep["phenotype"]))


def _solve_response_pair(
    *,
    x_pheno: np.ndarray,
    y_vec: np.ndarray,
    phylo_cov: np.ndarray,
    covariates: np.ndarray | None,
    weights_used: np.ndarray | None,
    family: str,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_target: int,
    use_pc: bool,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
) -> tuple[dict, dict]:
    """Run weighted and unweighted versions of one response model."""

    y_arr = np.asarray(y_vec, float)
    if str(solver_backend) in {"reverse_score", "pc_score"}:
        res_w = solve_reverse_score(
            x_pheno,
            y_arr,
            covariates=covariates,
            sample_weight=weights_used,
            ridge_lambda=ridge_lambda,
            feature_family=family,
        )
        if use_pc:
            return res_w, res_w
        res_uw = solve_reverse_score(
            x_pheno,
            y_arr,
            covariates=covariates,
            sample_weight=None,
            ridge_lambda=ridge_lambda,
            feature_family=family,
        )
        return res_w, res_uw

    res_w = solver_func(
        x_pheno,
        y_arr,
        phylo_cov,
        covariates=covariates,
        weights=weights_used,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho_blend=rho,
        pad_to_n=pad_target,
        solver_backend=solver_backend,
        options=SolverOptions(
            ridge_lambda=ridge_lambda,
            max_pql_dim=int(max_pql_dim),
            solver_backend=str(solver_backend),
            pql_iterations=int(pql_iterations),
            maxiter=int(solver_maxiter),
            firth_policy=str(firth_policy),
            use_firth=str(firth_policy).lower() != "never",
            firth_max_iter=int(firth_max_iter),
            firth_tol=float(firth_tol),
        ),
    )

    if use_pc:
        return res_w, res_w

    res_uw = solver_func(
        x_pheno,
        y_arr,
        phylo_cov,
        covariates=covariates,
        weights=None,
        family=family,
        ridge_lambda=ridge_lambda,
        neff_threshold=neff_threshold,
        rho_blend=rho,
        pad_to_n=pad_target,
        solver_backend=solver_backend,
        options=SolverOptions(
            ridge_lambda=ridge_lambda,
            max_pql_dim=int(max_pql_dim),
            solver_backend=str(solver_backend),
            pql_iterations=int(pql_iterations),
            maxiter=int(solver_maxiter),
            firth_policy=str(firth_policy),
            use_firth=str(firth_policy).lower() != "never",
            firth_max_iter=int(firth_max_iter),
            firth_tol=float(firth_tol),
        ),
    )
    return res_w, res_uw


def _finite_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def _effect_direction(effect: object, z_score: object = None) -> str:
    value = _finite_float(effect)
    if not np.isfinite(value):
        value = _finite_float(z_score)
    if not np.isfinite(value):
        return "unknown"
    if value > 0:
        return "enriched"
    if value < 0:
        return "depleted"
    return "neutral"


def _response_summary_fields(
    response: np.ndarray | None,
    phenotype: np.ndarray | None,
    *,
    n_eff: object,
    neff_threshold: float | None,
) -> dict[str, object]:
    if response is None:
        return {}
    arr = np.asarray(response, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    finite_values = arr[finite]
    n_species = int(arr.size)
    n_present = int(np.sum(finite_values > 0.0))
    n_absent = int(finite_values.size - n_present)
    finite_fraction = float(np.mean(finite)) if finite.size else float("nan")
    out: dict[str, object] = {
        "n_species": n_species,
        "feature_prevalence": (
            float(np.mean(finite_values > 0.0)) if finite_values.size else float("nan")
        ),
        "copy_number_mean": (
            float(np.mean(finite_values)) if finite_values.size else float("nan")
        ),
        "copy_number_variance": (
            float(np.var(finite_values)) if finite_values.size else float("nan")
        ),
        "finite_response_fraction": finite_fraction,
        "too_rare": bool(n_present < 2),
        "nearly_fixed": bool(n_absent < 2),
        "high_missingness": bool(
            np.isfinite(finite_fraction) and finite_fraction < 0.8
        ),
    }
    if phenotype is not None:
        pheno = np.asarray(phenotype, dtype=float).reshape(-1)
        pheno_finite = pheno[np.isfinite(pheno)]
        out["n_trait_positive"] = int(np.sum(pheno_finite > 0.5))
        out["n_trait_negative"] = int(np.sum(pheno_finite <= 0.5))
    n_eff_value = _finite_float(n_eff)
    out["low_effective_sample"] = bool(
        neff_threshold is not None
        and np.isfinite(n_eff_value)
        and n_eff_value < float(neff_threshold)
    )
    return out


def _solver_result_row(
    *,
    orthogroup_id: str,
    test_mode: str,
    predictor_source: str,
    use_pc: bool,
    weights_used: np.ndarray | None,
    res_w: dict,
    res_uw: dict,
    feature_metadata: dict | None = None,
    response: np.ndarray | None = None,
    phenotype: np.ndarray | None = None,
    family: str | None = None,
    neff_threshold: float | None = None,
) -> dict:
    """Normalize one solver response into the genome-wide stats schema."""

    beta = res_w.get("beta")
    z_score = res_w.get("z_beta")
    wald_p = res_w.get("wald_p")
    converged = res_w.get("converged")
    derived_solver_failed = not (
        np.isfinite(_finite_float(z_score)) and np.isfinite(_finite_float(wald_p))
    )
    solver_failed = bool(res_w.get("solver_failed", derived_solver_failed))
    convergence_status = res_w.get("convergence_status")
    convergence_warning = bool(res_w.get("convergence_warning", converged is False))
    if convergence_status is not None:
        convergence_status = str(convergence_status)
    elif solver_failed:
        convergence_status = "failed"
    elif convergence_warning:
        convergence_status = "warning"
    elif converged is True:
        convergence_status = "converged"
    else:
        convergence_status = "unknown"
    testable = bool(res_w.get("testable", not solver_failed))
    model_family = family
    if model_family is None:
        mode_lower = str(test_mode).lower()
        if "presence" in mode_lower:
            model_family = "bernoulli"
        elif any(token in mode_lower for token in ("copy", "count", "number")):
            model_family = "poisson"
        else:
            model_family = "unknown"
    row = {
        "orthogroup_id": orthogroup_id,
        "feature_id": orthogroup_id,
        "test_mode": test_mode,
        "model_family": model_family,
        "predictor_source": predictor_source,
        "solver_model": res_w.get("method", "pc_ridge" if use_pc else "weighted_ridge"),
        "beta": beta,
        "effect": beta,
        "direction": _effect_direction(beta, z_score),
        "se": res_w.get("se_beta"),
        "z_score": z_score,
        "wald_p": wald_p,
        "converged": converged,
        "convergence_status": convergence_status,
        "testable": testable,
        "solver_failed": bool(solver_failed),
        "convergence_warning": bool(convergence_warning),
        "n_eff": res_w.get("n_eff"),
        "rho_used": res_w.get("rho_used"),
        "z_score_weighted": z_score,
        "z_score_unweighted": res_uw.get("z_beta"),
        "bridge_applied": bool(weights_used is not None),
        "solver_method": res_w.get("solver_method"),
        "solver_iterations": res_w.get("solver_iterations"),
        "solver_condition": res_w.get("solver_condition"),
        "response_transform": res_w.get("transform"),
        "n_input_observations": res_w.get("n_input_observations"),
        "n_solver_observations": res_w.get("n_solver_observations"),
        "n_solver_dropped_nonfinite": res_w.get("n_solver_dropped_nonfinite"),
        "solver_error": res_w.get("error"),
        "solver_note": res_w.get("note"),
        "screen_backend": res_w.get("screen_backend"),
        "screen_trait_family": res_w.get("screen_trait_family"),
        "screen_feature_family": res_w.get("screen_feature_family"),
        "screen_statistic": res_w.get("screen_statistic"),
        "screen_feature_standardized": res_w.get("screen_feature_standardized"),
    }
    row.update(
        _response_summary_fields(
            response,
            phenotype,
            n_eff=res_w.get("n_eff"),
            neff_threshold=neff_threshold,
        )
    )
    if feature_metadata:
        for key, value in feature_metadata.items():
            if key == "feature_id":
                continue
            row.setdefault(key, value)
    row.setdefault("feature_type", "orthogroup")
    row.setdefault("parent_orthogroup_id", orthogroup_id)
    return row


def _solve_for_predictors(
    *,
    orthogroup_id: str,
    predictors: tuple[np.ndarray, np.ndarray],
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    predictor_source: str,
    feature_metadata: dict | None = None,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
):
    """Run ridge models for a single (presence, copy) predictor pair."""

    x_presence, x_copynumber = predictors
    use_pc = _use_pc_fallback(
        prep,
        neff_threshold,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )
    extra_covs, weights_used = _solver_covariates_and_weights(
        prep, use_pc, solver_backend
    )

    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )

    pad_target = _solver_pad_target(prep, pad_length)

    rows = []
    for test_mode, y_vec, family in (
        ("presence_absence", x_presence, "bernoulli"),
        ("copy_number", x_copynumber, "poisson"),
    ):
        cache_key = None
        if solver_func is solve_glmm_robust and not _is_screen_backend(solver_backend):
            cache_key = _exact_response_cache_key(
                y_vec=y_vec,
                prep=prep,
                family=family,
                ridge_lambda=ridge_lambda,
                neff_threshold=neff_threshold,
                rho=rho,
                pad_target=pad_target,
                use_pc=use_pc,
                solver_backend=solver_backend,
                max_pql_dim=max_pql_dim,
                pql_iterations=pql_iterations,
                solver_maxiter=solver_maxiter,
                firth_policy=firth_policy,
                firth_max_iter=firth_max_iter,
                firth_tol=firth_tol,
            )
        cached = _EXACT_RESPONSE_RESULT_CACHE.get(cache_key) if cache_key else None
        if cached is None:
            res_w, res_uw = _solve_response_pair(
                x_pheno=x_pheno,
                y_vec=y_vec,
                phylo_cov=prep["phylo_cov"],
                covariates=covs,
                weights_used=weights_used,
                family=family,
                ridge_lambda=ridge_lambda,
                neff_threshold=neff_threshold,
                rho=rho,
                pad_target=pad_target,
                use_pc=use_pc,
                solver_backend=solver_backend,
                max_pql_dim=max_pql_dim,
                pql_iterations=pql_iterations,
                solver_maxiter=solver_maxiter,
                firth_policy=firth_policy,
                firth_max_iter=firth_max_iter,
                firth_tol=firth_tol,
                solver_func=solver_func,
            )
            if cache_key is not None:
                if len(_EXACT_RESPONSE_RESULT_CACHE) > 20000:
                    _EXACT_RESPONSE_RESULT_CACHE.clear()
                _EXACT_RESPONSE_RESULT_CACHE[cache_key] = (dict(res_w), dict(res_uw))
        else:
            res_w, res_uw = dict(cached[0]), dict(cached[1])
        rows.append(
            _solver_result_row(
                orthogroup_id=orthogroup_id,
                test_mode=test_mode,
                predictor_source=predictor_source,
                use_pc=use_pc,
                weights_used=weights_used,
                res_w=res_w,
                res_uw=res_uw,
                feature_metadata=feature_metadata,
                response=y_vec,
                phenotype=prep["phenotype"],
                family=family,
                neff_threshold=neff_threshold,
            )
        )
    return rows


def _solve_for_feature_row(
    *,
    feature_id: str,
    counts_row: np.ndarray,
    feature_metadata: dict,
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    predictor_source: str,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
    solver_func=solve_glmm_robust,
) -> list[dict]:
    """Run ridge models for the mode family implied by a feature row."""

    use_pc = _use_pc_fallback(
        prep,
        neff_threshold,
        solver_backend=solver_backend,
        max_pql_dim=max_pql_dim,
    )
    extra_covs, weights_used = _solver_covariates_and_weights(
        prep, use_pc, solver_backend
    )
    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )
    pad_target = _solver_pad_target(prep, pad_length)

    rows: list[dict] = []
    feature_type = str(feature_metadata.get("feature_type", "orthogroup"))
    for test_mode, y_vec, family in mode_specs_for_feature(counts_row, feature_type):
        cache_key = None
        if solver_func is solve_glmm_robust and not _is_screen_backend(solver_backend):
            cache_key = _exact_response_cache_key(
                y_vec=y_vec,
                prep=prep,
                family=family,
                ridge_lambda=ridge_lambda,
                neff_threshold=neff_threshold,
                rho=rho,
                pad_target=pad_target,
                use_pc=use_pc,
                solver_backend=solver_backend,
                max_pql_dim=max_pql_dim,
                pql_iterations=pql_iterations,
                solver_maxiter=solver_maxiter,
                firth_policy=firth_policy,
                firth_max_iter=firth_max_iter,
                firth_tol=firth_tol,
            )
        cached = _EXACT_RESPONSE_RESULT_CACHE.get(cache_key) if cache_key else None
        if cached is None:
            res_w, res_uw = _solve_response_pair(
                x_pheno=x_pheno,
                y_vec=y_vec,
                phylo_cov=prep["phylo_cov"],
                covariates=covs,
                weights_used=weights_used,
                family=family,
                ridge_lambda=ridge_lambda,
                neff_threshold=neff_threshold,
                rho=rho,
                pad_target=pad_target,
                use_pc=use_pc,
                solver_backend=solver_backend,
                max_pql_dim=max_pql_dim,
                pql_iterations=pql_iterations,
                solver_maxiter=solver_maxiter,
                firth_policy=firth_policy,
                firth_max_iter=firth_max_iter,
                firth_tol=firth_tol,
                solver_func=solver_func,
            )
            if cache_key is not None:
                if len(_EXACT_RESPONSE_RESULT_CACHE) > 20000:
                    _EXACT_RESPONSE_RESULT_CACHE.clear()
                _EXACT_RESPONSE_RESULT_CACHE[cache_key] = (dict(res_w), dict(res_uw))
        else:
            res_w, res_uw = dict(cached[0]), dict(cached[1])
        rows.append(
            _solver_result_row(
                orthogroup_id=feature_id,
                test_mode=test_mode,
                predictor_source=predictor_source,
                use_pc=use_pc,
                weights_used=weights_used,
                res_w=res_w,
                res_uw=res_uw,
                feature_metadata=feature_metadata,
                response=y_vec,
                phenotype=prep["phenotype"],
                family=family,
                neff_threshold=neff_threshold,
            )
        )
    return rows


def run_on_tree(
    tree_path: Path,
    prep: dict,
    ridge_lambda: float,
    neff_threshold: float,
    rho: float,
    pad_length: int | None,
    solver_backend: str = "auto",
    max_pql_dim: int = 512,
    pql_iterations: int = 3,
    solver_maxiter: int = 1000,
    firth_policy: str = "always",
    firth_max_iter: int = 25,
    firth_tol: float = 1e-5,
):
    # Suppress taxon parsing to handle duplicate labels (alternative isoforms)
    t = dendropy.Tree.get(
        path=str(tree_path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )
    species_list = list(prep["species_list"])
    predictors = generate_predictors_from_tree(t, species_list)

    try:
        return _solve_for_predictors(
            orthogroup_id=tree_path.name.replace("_tree.txt", ""),
            predictors=predictors,
            prep=prep,
            ridge_lambda=ridge_lambda,
            neff_threshold=neff_threshold,
            rho=rho,
            pad_length=pad_length,
            predictor_source="tree",
            solver_backend=solver_backend,
            max_pql_dim=max_pql_dim,
            pql_iterations=pql_iterations,
            solver_maxiter=solver_maxiter,
            firth_policy=firth_policy,
            firth_max_iter=firth_max_iter,
            firth_tol=firth_tol,
        )
    except ValueError as e:
        # Skip orthogroups with only one class (all 0 or all 1 in phenotype)
        if "only one class" in str(e):
            import sys

            print(f"Skipping {tree_path.name}: {e}", file=sys.stderr)
            return []  # Return empty list - this orthogroup will be skipped
        raise


def _load_resume_rows(
    args: argparse.Namespace, checkpoint_path: Path | None
) -> tuple[list[dict], set[str], int]:
    """Load checkpoint rows and completed OG ids for resume mode."""

    if not args.resume or checkpoint_path is None:
        return [], set(), 0

    resume_path = _find_resume_checkpoint(args, checkpoint_path)
    if resume_path is None:
        return [], set(), 0

    resume_df = pd.read_csv(resume_path)
    rows = resume_df.to_dict("records")
    done_ogs = set(resume_df["orthogroup_id"].astype(str).unique())
    print(
        f"[solver] Resume: loaded {len(rows)} rows ({len(done_ogs)} OGs) from {resume_path}"
    )
    return rows, done_ogs, len(rows)


def _maybe_write_checkpoint(
    *,
    rows: list[dict],
    checkpoint_path: Path | None,
    checkpoint_every: int,
    checkpoint_written: int,
    progress_logger: AsyncProgressLogger,
) -> int:
    """Write a checkpoint when enough new rows have accumulated."""

    if checkpoint_path is None:
        return checkpoint_written
    if len(rows) - checkpoint_written < checkpoint_every:
        return checkpoint_written
    write_checkpoint(rows, checkpoint_path)
    progress_logger.put(f"[solver] checkpoint -> {checkpoint_path} ({len(rows)} rows)")
    return len(rows)


def _solve_count_matrix_rows(
    *,
    family_ids: list[str],
    counts: np.ndarray,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    solve_func=_solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve all count-matrix rows, handling resume, progress, and checkpoints."""

    all_rows, done_ogs, checkpoint_written = _load_resume_rows(args, checkpoint_path)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        n_families = len(family_ids)
        for og_index, (fam_id, row) in enumerate(zip(family_ids, counts)):
            if fam_id in done_ogs:
                continue
            og_start = clock()
            predictors = matrix_to_predictors(row)
            all_rows.extend(
                solve_func(
                    orthogroup_id=fam_id,
                    predictors=predictors,
                    prep=prep,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho=rho,
                    pad_length=args.pad_length,
                    predictor_source="matrix",
                    solver_backend=getattr(args, "solver_backend", "auto"),
                    max_pql_dim=getattr(args, "max_pql_dim", 512),
                    pql_iterations=getattr(args, "pql_iterations", 3),
                    solver_maxiter=getattr(args, "solver_maxiter", 1000),
                    firth_policy=getattr(args, "firth_policy", "always"),
                    firth_max_iter=getattr(args, "firth_max_iter", 25),
                    firth_tol=getattr(args, "firth_tol", 1e-5),
                )
            )
            elapsed = clock() - og_start
            total = clock() - loop_start
            logger.put(
                f"[solver] OG {og_index + 1}/{n_families} {fam_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = _maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def _solve_feature_matrix_rows(
    *,
    feature_ids: list[str],
    counts: np.ndarray,
    metadata_by_id: dict[str, dict],
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve all normalized feature rows, handling resume and checkpoints."""

    if _is_screen_backend(getattr(args, "solver_backend", "auto")):
        return _solve_feature_matrix_row_iter_screen(
            feature_rows=(
                type(
                    "FeatureCompatRow",
                    (),
                    {
                        "feature_id": feature_id,
                        "counts": row,
                        "metadata": metadata_by_id.get(str(feature_id), {}),
                        "row_index": index,
                    },
                )
                for index, (feature_id, row) in enumerate(zip(feature_ids, counts))
            ),
            n_features=len(feature_ids),
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=None,
            clock=clock,
        )

    all_rows, done_ogs, checkpoint_written = _load_resume_rows(args, checkpoint_path)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        n_features = len(feature_ids)
        for feature_index, (feature_id, row) in enumerate(zip(feature_ids, counts)):
            if feature_id in done_ogs:
                continue
            feature_start = clock()
            all_rows.extend(
                _solve_for_feature_row(
                    feature_id=feature_id,
                    counts_row=row,
                    feature_metadata=metadata_by_id.get(str(feature_id), {}),
                    prep=prep,
                    ridge_lambda=args.ridge_lambda,
                    neff_threshold=args.neff_threshold,
                    rho=rho,
                    pad_length=args.pad_length,
                    predictor_source="feature_matrix",
                    solver_backend=getattr(args, "solver_backend", "auto"),
                    max_pql_dim=getattr(args, "max_pql_dim", 512),
                    pql_iterations=getattr(args, "pql_iterations", 3),
                    solver_maxiter=getattr(args, "solver_maxiter", 1000),
                    firth_policy=getattr(args, "firth_policy", "always"),
                    firth_max_iter=getattr(args, "firth_max_iter", 25),
                    firth_tol=getattr(args, "firth_tol", 1e-5),
                )
            )
            elapsed = clock() - feature_start
            total = clock() - loop_start
            logger.put(
                f"[solver] feature {feature_index + 1}/{n_features} {feature_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = _maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def _solve_feature_matrix_row_iter(
    *,
    feature_rows,
    n_features: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve streamed normalized feature rows, handling resume and checkpoints."""

    if _is_screen_backend(getattr(args, "solver_backend", "auto")):
        return _solve_feature_matrix_row_iter_screen(
            feature_rows=feature_rows,
            n_features=n_features,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=output_writer,
            clock=clock,
        )

    all_rows, done_ogs, checkpoint_written = _load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        for feature in feature_rows:
            feature_id = str(feature.feature_id)
            if feature_id in done_ogs:
                continue
            feature_start = clock()
            solved_rows = _solve_for_feature_row(
                feature_id=feature_id,
                counts_row=feature.counts,
                feature_metadata=feature.metadata,
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=rho,
                pad_length=args.pad_length,
                predictor_source="feature_matrix",
                solver_backend=getattr(args, "solver_backend", "auto"),
                max_pql_dim=getattr(args, "max_pql_dim", 512),
                pql_iterations=getattr(args, "pql_iterations", 3),
                solver_maxiter=getattr(args, "solver_maxiter", 1000),
                firth_policy=getattr(args, "firth_policy", "always"),
                firth_max_iter=getattr(args, "firth_max_iter", 25),
                firth_tol=getattr(args, "firth_tol", 1e-5),
            )
            if output_writer is not None:
                output_writer.append(solved_rows)
                if checkpoint_path is not None:
                    all_rows.extend(solved_rows)
            else:
                all_rows.extend(solved_rows)
            elapsed = clock() - feature_start
            total = clock() - loop_start
            logger.put(
                f"[solver] feature {feature.row_index + 1}/{n_features} {feature_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = _maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def _screen_batch_bounds(batch) -> tuple[int, int, str, str]:
    first_index = int(getattr(batch[0], "row_index", 0)) + 1
    last_index = int(getattr(batch[-1], "row_index", first_index - 1)) + 1
    return first_index, last_index, str(batch[0].feature_id), str(batch[-1].feature_id)


def _screen_batch_tasks(batch) -> list[tuple[str, str, np.ndarray, str, dict]]:
    tasks: list[tuple[str, str, np.ndarray, str, dict]] = []
    for feature in batch:
        feature_id = str(feature.feature_id)
        metadata = dict(feature.metadata or {})
        feature_type = str(metadata.get("feature_type", "orthogroup"))
        for test_mode, y_vec, family in mode_specs_for_feature(
            feature.counts, feature_type
        ):
            tasks.append((feature_id, test_mode, y_vec, family, metadata))
    return tasks


def _solve_screen_batch_tasks(
    tasks: list[tuple[str, str, np.ndarray, str, dict]],
    *,
    x_pheno: np.ndarray,
    covs: np.ndarray | None,
    weights_used: np.ndarray | None,
    prep: dict,
    args: argparse.Namespace,
    use_pc: bool,
) -> list[dict]:
    responses = np.vstack([np.asarray(task[2], dtype=float) for task in tasks])
    families = [task[3] for task in tasks]
    results = solve_reverse_score_batch(
        x_pheno,
        responses,
        covariates=covs,
        sample_weight=weights_used,
        ridge_lambda=args.ridge_lambda,
        feature_families=families,
    )
    solved_rows = []
    for (feature_id, test_mode, y_vec, family, metadata), result in zip(
        tasks, results
    ):
        solved_rows.append(
            _solver_result_row(
                orthogroup_id=feature_id,
                test_mode=test_mode,
                predictor_source="feature_matrix",
                use_pc=use_pc,
                weights_used=weights_used,
                res_w=result,
                res_uw=result,
                feature_metadata=metadata,
                response=y_vec,
                phenotype=prep["phenotype"],
                family=family,
                neff_threshold=args.neff_threshold,
            )
        )
    return solved_rows


def _append_streamed_solver_rows(
    all_rows: list[dict],
    solved_rows: list[dict],
    *,
    output_writer: StreamingResultWriter | None,
    checkpoint_path: Path | None,
) -> None:
    if output_writer is not None:
        output_writer.append(solved_rows)
        if checkpoint_path is not None:
            all_rows.extend(solved_rows)
    else:
        all_rows.extend(solved_rows)


def _solve_feature_matrix_row_iter_screen(
    *,
    feature_rows,
    n_features: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve streamed feature rows with vectorized reverse-score batches."""

    del rho  # The reverse-score screen does not use phylogenetic rho blending.

    all_rows, done_ogs, checkpoint_written = _load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    use_pc = _use_pc_fallback(
        prep,
        args.neff_threshold,
        solver_backend=getattr(args, "solver_backend", "auto"),
        max_pql_dim=getattr(args, "max_pql_dim", 512),
    )
    extra_covs, weights_used = _solver_covariates_and_weights(
        prep, use_pc, getattr(args, "solver_backend", "auto")
    )
    x_pheno, covs = assemble_design_matrix(
        prep["phenotype"],
        busco_completeness=prep.get("busco"),
        extra_covariates=extra_covs,
    )
    batch_size = max(1, int(getattr(args, "screen_batch_size", 200) or 200))
    batch = []

    def flush_batch() -> None:
        nonlocal checkpoint_written, batch
        if not batch:
            return
        batch_start = clock()
        first_index, last_index, first_id, last_id = _screen_batch_bounds(batch)
        tasks = _screen_batch_tasks(batch)
        if not tasks:
            batch = []
            return

        solved_rows = _solve_screen_batch_tasks(
            tasks,
            x_pheno=x_pheno,
            covs=covs,
            weights_used=weights_used,
            prep=prep,
            args=args,
            use_pc=use_pc,
        )
        _append_streamed_solver_rows(
            all_rows,
            solved_rows,
            output_writer=output_writer,
            checkpoint_path=checkpoint_path,
        )
        elapsed = clock() - batch_start
        total = clock() - loop_start
        logger.put(
            f"[solver] screen batch features {first_index}-{last_index}/{n_features} "
            f"{first_id}..{last_id}: {len(tasks)} tests in {elapsed:.2f}s "
            f"(total {total:.1f}s)"
        )
        checkpoint_written = _maybe_write_checkpoint(
            rows=all_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_every=args.checkpoint_every,
            checkpoint_written=checkpoint_written,
            progress_logger=logger,
        )
        batch = []

    try:
        for feature in feature_rows:
            feature_id = str(feature.feature_id)
            if feature_id in done_ogs:
                continue
            batch.append(feature)
            if len(batch) >= batch_size:
                flush_batch()
        flush_batch()
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def _solve_count_matrix_row_iter(
    *,
    matrix_rows,
    n_families: int,
    prep: dict,
    args: argparse.Namespace,
    rho: float,
    checkpoint_path: Path | None,
    solve_func=_solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
    clock=time.time,
) -> list[dict]:
    """Solve streamed count-matrix rows, handling resume and checkpoints."""

    all_rows, done_ogs, checkpoint_written = _load_resume_rows(args, checkpoint_path)
    if output_writer is not None and all_rows:
        output_writer.append(all_rows)
    logger = progress_logger or AsyncProgressLogger().start()
    owns_logger = progress_logger is None
    loop_start = clock()
    try:
        for matrix_row in matrix_rows:
            fam_id = str(matrix_row.row_id)
            if fam_id in done_ogs:
                continue
            og_start = clock()
            predictors = matrix_to_predictors(matrix_row.counts)
            solved_rows = solve_func(
                orthogroup_id=fam_id,
                predictors=predictors,
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=rho,
                pad_length=args.pad_length,
                predictor_source="matrix",
                solver_backend=getattr(args, "solver_backend", "auto"),
                max_pql_dim=getattr(args, "max_pql_dim", 512),
                pql_iterations=getattr(args, "pql_iterations", 3),
                solver_maxiter=getattr(args, "solver_maxiter", 1000),
                firth_policy=getattr(args, "firth_policy", "always"),
                firth_max_iter=getattr(args, "firth_max_iter", 25),
                firth_tol=getattr(args, "firth_tol", 1e-5),
            )
            if output_writer is not None:
                output_writer.append(solved_rows)
                if checkpoint_path is not None:
                    all_rows.extend(solved_rows)
            else:
                all_rows.extend(solved_rows)
            elapsed = clock() - og_start
            total = clock() - loop_start
            logger.put(
                f"[solver] OG {matrix_row.row_index + 1}/{n_families} {fam_id}: "
                f"{elapsed:.2f}s (total {total:.1f}s)"
            )
            checkpoint_written = _maybe_write_checkpoint(
                rows=all_rows,
                checkpoint_path=checkpoint_path,
                checkpoint_every=args.checkpoint_every,
                checkpoint_written=checkpoint_written,
                progress_logger=logger,
            )
    finally:
        if owns_logger:
            logger.close(timeout=10)
    return all_rows


def run_count_matrix(
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    *,
    solve_func=_solve_for_predictors,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
) -> tuple[list[dict], int]:
    """Run solver on a count matrix and return rows plus matrix family count."""

    if getattr(args, "build_matrix_cache", False):
        if not getattr(args, "matrix_cache", None):
            raise ValueError("--build-matrix-cache requires --matrix-cache")
        build_matrix_cache(
            args.count_matrix,
            args.matrix_cache,
            prep["species_list"],
            sep=args.count_matrix_sep,
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type="orthogroup",
            matrix_kind="count",
            layout=getattr(args, "matrix_cache_layout", "dense"),
        )
    if getattr(args, "matrix_cache", None):
        store = MatrixStore(
            cache_path=args.matrix_cache,
            species_list=prep["species_list"],
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type="orthogroup",
        )
        n_families = store.n_rows
        start, end = store.chunk_bounds(args.chunk_index, args.n_chunks)
        if args.n_chunks > 1:
            print(
                f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
                f"OGs {start}-{end - 1} ({max(0, end - start)} total)",
                flush=False,
            )
        checkpoint_path = (
            _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
        )
        args._matrix_store_mode = "cache"
        rows = _solve_count_matrix_row_iter(
            matrix_rows=store.iter_rows(row_start=start, row_end=end),
            n_families=n_families,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            solve_func=solve_func,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_families

    if getattr(args, "count_matrix_stream", True):
        store = MatrixStore(
            matrix_path=args.count_matrix,
            species_list=prep["species_list"],
            sep=args.count_matrix_sep,
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type="orthogroup",
        )
        n_families = store.n_rows
        start, end = store.chunk_bounds(args.chunk_index, args.n_chunks)
        if args.n_chunks > 1:
            print(
                f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
                f"OGs {start}-{end - 1} ({max(0, end - start)} total)",
                flush=False,
            )
        checkpoint_path = (
            _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
        )
        args._matrix_store_mode = "stream"
        rows = _solve_count_matrix_row_iter(
            matrix_rows=store.iter_rows(row_start=start, row_end=end),
            n_families=n_families,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            solve_func=solve_func,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_families

    family_ids, counts = load_count_matrix(
        args.count_matrix, prep["species_list"], sep=args.count_matrix_sep
    )
    n_families = len(family_ids)
    if args.n_chunks > 1:
        family_ids, counts, start, end = slice_family_chunk(
            family_ids, counts, args.chunk_index, args.n_chunks
        )
        print(
            f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
            f"OGs {start}-{end - 1} ({len(family_ids)} total)",
            flush=False,
        )
    checkpoint_path = (
        _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
    )
    rows = _solve_count_matrix_rows(
        family_ids=family_ids,
        counts=counts,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=checkpoint_path,
        solve_func=solve_func,
        progress_logger=progress_logger,
    )
    return rows, n_families


def _feature_paths_from_orthofinder(
    args: argparse.Namespace, prep: dict
) -> dict[str, str]:
    bundle = load_orthofinder_features(
        args.orthofinder_results,
        list(prep["species_list"]),
        include_orthogroups=bool(args.include_orthogroups),
        include_hogs=bool(args.include_hogs),
        include_duplications=bool(args.include_duplications),
        include_xenologs=bool(args.include_xenologs),
        hog_prune_similarity=float(args.hog_prune_similarity),
        hog_max_per_parent=int(args.hog_max_per_parent),
        hog_levels=args.hog_levels,
    )
    return write_feature_bundle(
        bundle,
        Path(args.out_csv).parent,
        prefix="orthofinder_features",
        source={
            "orthofinder_results": args.orthofinder_results,
            "include_orthogroups": bool(args.include_orthogroups),
            "include_hogs": bool(args.include_hogs),
            "include_duplications": bool(args.include_duplications),
            "include_xenologs": bool(args.include_xenologs),
            "hog_prune_similarity": float(args.hog_prune_similarity),
            "hog_max_per_parent": int(args.hog_max_per_parent),
            "hog_levels": args.hog_levels,
        },
    )


def run_feature_matrix(
    args: argparse.Namespace,
    prep: dict,
    rho: float,
    *,
    progress_logger: AsyncProgressLogger | None = None,
    output_writer: StreamingResultWriter | None = None,
) -> tuple[list[dict], int, dict[str, str]]:
    """Run solver on a normalized feature matrix."""

    generated_paths: dict[str, str] = {}
    feature_matrix = args.feature_matrix
    feature_metadata = args.feature_metadata
    if getattr(args, "orthofinder_results", None):
        generated_paths = _feature_paths_from_orthofinder(args, prep)
        feature_matrix = generated_paths["feature_matrix"]
        feature_metadata = generated_paths["feature_metadata"]

    if getattr(args, "build_matrix_cache", False):
        if not getattr(args, "matrix_cache", None):
            raise ValueError("--build-matrix-cache requires --matrix-cache")
        build_matrix_cache(
            feature_matrix,
            args.matrix_cache,
            prep["species_list"],
            metadata_path=feature_metadata,
            sep=args.feature_matrix_sep,
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type=getattr(args, "feature_type", "orthogroup"),
            matrix_kind="feature",
            layout=getattr(args, "matrix_cache_layout", "dense"),
        )
    if getattr(args, "matrix_cache", None) and not getattr(
        args, "orthofinder_results", None
    ):
        store = MatrixStore(
            cache_path=args.matrix_cache,
            species_list=prep["species_list"],
            chunksize=getattr(args, "matrix_read_batch_size", 20000),
            default_feature_type=getattr(args, "feature_type", "orthogroup"),
        )
        n_features = store.n_rows
        start, end = store.chunk_bounds(args.chunk_index, args.n_chunks)
        if args.n_chunks > 1:
            print(
                f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
                f"features {start}-{end - 1} ({max(0, end - start)} total)",
                flush=False,
            )
        checkpoint_path = (
            _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
        )
        args._feature_matrix_load_mode = "cache"
        args._matrix_store_mode = "cache"
        rows = _solve_feature_matrix_row_iter(
            feature_rows=(
                type(
                    "FeatureCompatRow",
                    (),
                    {
                        "feature_id": row.row_id,
                        "counts": row.counts,
                        "metadata": row.metadata,
                        "row_index": row.row_index,
                    },
                )
                for row in store.iter_rows(row_start=start, row_end=end)
            ),
            n_features=n_features,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_features, generated_paths

    if not getattr(args, "orthofinder_results", None):
        n_features = count_feature_matrix_rows(feature_matrix)
        start, end = feature_chunk_bounds(n_features, args.chunk_index, args.n_chunks)
        if args.n_chunks > 1:
            print(
                f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
                f"features {start}-{end - 1} ({max(0, end - start)} total)",
                flush=False,
            )
        checkpoint_path = (
            _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
        )
        feature_rows = iter_feature_matrix_rows(
            feature_matrix,
            prep["species_list"],
            metadata_path=feature_metadata,
            sep=args.feature_matrix_sep,
            chunksize=getattr(args, "feature_matrix_read_chunksize", 20000),
            row_start=start,
            row_end=end,
        )
        args._feature_matrix_load_mode = "stream"
        rows = _solve_feature_matrix_row_iter(
            feature_rows=feature_rows,
            n_features=n_features,
            prep=prep,
            args=args,
            rho=rho,
            checkpoint_path=checkpoint_path,
            progress_logger=progress_logger,
            output_writer=output_writer,
        )
        return rows, n_features, generated_paths

    feature_ids, counts, metadata_by_id = load_feature_bundle(
        feature_matrix,
        prep["species_list"],
        metadata_path=feature_metadata,
        sep=args.feature_matrix_sep,
    )
    args._feature_matrix_load_mode = "eager"
    n_features = len(feature_ids)
    if args.n_chunks > 1:
        feature_ids, counts, start, end = slice_family_chunk(
            feature_ids, counts, args.chunk_index, args.n_chunks
        )
        print(
            f"[solver] Chunk {args.chunk_index}/{args.n_chunks}: "
            f"features {start}-{end - 1} ({len(feature_ids)} total)",
            flush=False,
        )
    checkpoint_path = (
        _resolve_checkpoint_path(args) if args.checkpoint_every > 0 else None
    )
    rows = _solve_feature_matrix_rows(
        feature_ids=feature_ids,
        counts=counts,
        metadata_by_id=metadata_by_id,
        prep=prep,
        args=args,
        rho=rho,
        checkpoint_path=checkpoint_path,
        progress_logger=progress_logger,
    )
    return rows, n_features, generated_paths


def _resolve_rho_blend(args: argparse.Namespace, prep: dict) -> float:
    rho = args.rho_blend
    if not args.auto_rho:
        return rho

    n = len(prep["phenotype"])
    pql_dim = n + 3
    solver_backend = getattr(args, "solver_backend", "auto")
    max_pql_dim = int(getattr(args, "max_pql_dim", 512))
    scalable_backend = solver_backend in {
        "pc_ridge",
        "ridge",
        "pc_score",
        "reverse_score",
    }
    auto_uses_scalable_backend = (
        solver_backend == "auto" and max_pql_dim > 0 and pql_dim > max_pql_dim
    )
    if scalable_backend or auto_uses_scalable_backend:
        print(
            "Auto-rho: skipped dense tuning because scalable solver backend is active"
        )
        return rho

    rho_opt = find_optimal_rho(prep["phylo_cov"], target_neff=args.neff_threshold)
    rho = min(1.0, rho_opt + 0.05)
    print(f"Auto-rho: optimal={rho_opt:.4f}, using={rho:.4f} (with +0.05 margin)")
    return rho


def _run_solver_inputs(args: argparse.Namespace, prep: dict, rho: float) -> tuple[
    list[dict],
    list[Path],
    int,
    dict[str, str],
    StreamingResultWriter | None,
    bool,
]:
    all_rows: list[dict] = []
    tree_paths: list[Path] = []
    n_families = 0
    feature_paths: dict[str, str] = {}
    output_writer = None
    streamed_output = False
    if getattr(args, "count_matrix", None):
        output_writer = StreamingResultWriter(
            Path(args.out_csv),
            args.out_format,
            batch_size=getattr(args, "matrix_read_batch_size", 20000),
        )
        all_rows, n_families = run_count_matrix(
            args, prep, rho, output_writer=output_writer
        )
        streamed_output = True
    elif getattr(args, "feature_matrix", None) or getattr(
        args, "orthofinder_results", None
    ):
        if getattr(args, "feature_matrix", None) and not getattr(
            args, "orthofinder_results", None
        ):
            output_writer = StreamingResultWriter(
                Path(args.out_csv),
                args.out_format,
                batch_size=getattr(args, "matrix_read_batch_size", 20000),
            )
        all_rows, n_families, feature_paths = run_feature_matrix(
            args, prep, rho, output_writer=output_writer
        )
        streamed_output = output_writer is not None
    else:
        tree_paths = tree_paths_from_args(args)
        for p in tree_paths:
            all_rows.extend(
                run_on_tree(
                    p,
                    prep,
                    args.ridge_lambda,
                    args.neff_threshold,
                    rho,
                    args.pad_length,
                    args.solver_backend,
                    args.max_pql_dim,
                    getattr(args, "pql_iterations", 3),
                    getattr(args, "solver_maxiter", 1000),
                    getattr(args, "firth_policy", "always"),
                    getattr(args, "firth_max_iter", 25),
                    getattr(args, "firth_tol", 1e-5),
                )
            )
    return (
        all_rows,
        tree_paths,
        n_families,
        feature_paths,
        output_writer,
        streamed_output,
    )


def _write_solver_results(
    *,
    args: argparse.Namespace,
    rho: float,
    all_rows: list[dict],
    tree_paths: list[Path],
    n_families: int,
    feature_paths: dict[str, str],
    output_writer: StreamingResultWriter | None,
    streamed_output: bool,
) -> tuple[list[str], int, dict]:
    out_csv = Path(args.out_csv)
    if output_writer is not None:
        if output_writer.rows_written == 0 and all_rows:
            output_writer.append(all_rows)
        written = output_writer.close()
        n_output_rows = output_writer.rows_written
    else:
        df = pd.DataFrame(all_rows)
        written = write_solver_outputs(df, out_csv, args.out_format)
        n_output_rows = len(all_rows)
    meta = build_solver_meta(tree_paths, n_families, args, rho)
    meta["result_write_mode"] = "stream" if streamed_output else "eager"
    if feature_paths:
        meta.update(feature_paths)
    Path(args.out_meta).write_text(json.dumps(meta, indent=2))
    return written, n_output_rows, meta


def _write_solver_provenance(
    *,
    args: argparse.Namespace,
    repo_root: Path,
    written: list[str],
    feature_paths: dict[str, str],
    meta: dict,
) -> None:
    input_paths = solver_input_paths(args)
    output_paths = written + [args.out_meta] + list(feature_paths.values())
    if args.checkpoint_every > 0:
        ckpt = _resolve_checkpoint_path(args)
        if ckpt.exists():
            output_paths.append(str(ckpt))
    write_provenance(
        Path(args.out_meta).with_name(Path(args.out_meta).stem + "_provenance.json"),
        repo_root=repo_root,
        argv=sys.argv,
        inputs=input_paths,
        outputs=output_paths,
        extra={"stage": "run_ridge_solver", "meta": meta},
    )


def main(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prep = load_prep_bundle(args.prep_npz)
    validate_prep_bundle(prep)

    rho = _resolve_rho_blend(args, prep)
    (
        all_rows,
        tree_paths,
        n_families,
        feature_paths,
        output_writer,
        streamed_output,
    ) = _run_solver_inputs(args, prep, rho)
    written, n_output_rows, meta = _write_solver_results(
        args=args,
        rho=rho,
        all_rows=all_rows,
        tree_paths=tree_paths,
        n_families=n_families,
        feature_paths=feature_paths,
        output_writer=output_writer,
        streamed_output=streamed_output,
    )
    _write_solver_provenance(
        args=args,
        repo_root=repo_root,
        written=written,
        feature_paths=feature_paths,
        meta=meta,
    )
    out_csv = Path(args.out_csv)
    target_desc = ", ".join(written) if written else str(out_csv)
    print(f"Wrote {target_desc} ({n_output_rows} rows)")


def _resolve_checkpoint_path(args: argparse.Namespace) -> Path:
    if getattr(args, "checkpoint_path", None):
        return Path(args.checkpoint_path)
    out_csv = Path(args.out_csv)
    return out_csv.parent / "checkpoints" / f"{out_csv.stem}.checkpoint.csv"


def _legacy_checkpoint_path(args: argparse.Namespace) -> Path:
    return Path(args.out_csv).with_suffix(".checkpoint.csv")


def _find_resume_checkpoint(args: argparse.Namespace, preferred: Path) -> Path | None:
    if preferred.exists():
        return preferred
    legacy = _legacy_checkpoint_path(args)
    if legacy.exists():
        print(
            f"WARNING: using legacy sibling checkpoint {legacy}; future checkpoints will be written to {preferred}",
            file=sys.stderr,
        )
        return legacy
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run ridge solver across gene trees or count matrices"
    )
    p.add_argument("--prep-npz", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--gene-tree-glob", help="Glob for *_tree.txt files")
    group.add_argument(
        "--gene-tree-list", help="Text file listing gene tree paths (one per line)"
    )
    group.add_argument(
        "--count-matrix",
        help="Tabular gene-family-by-species counts (first column IDs, others species)",
    )
    group.add_argument(
        "--feature-matrix",
        help="Normalized feature-by-species count matrix with feature IDs in the first column",
    )
    group.add_argument(
        "--orthofinder-results",
        help="OrthoFinder Results_* directory; scans HOGs, duplications, and putative xenologs",
    )
    p.add_argument(
        "--count-matrix-sep",
        default=None,
        help="Field separator for --count-matrix (default: auto-detect)",
    )
    p.add_argument(
        "--feature-matrix-sep",
        default="\t",
        help="Field separator for --feature-matrix (default: tab)",
    )
    p.add_argument(
        "--feature-metadata",
        default=None,
        help="Optional metadata TSV for --feature-matrix",
    )
    p.add_argument(
        "--feature-type",
        default="orthogroup",
        help="Default feature_type used when metadata is absent",
    )
    p.add_argument(
        "--feature-matrix-read-chunksize",
        type=int,
        default=20000,
        help="Rows per pandas chunk when streaming --feature-matrix scans",
    )
    p.add_argument(
        "--matrix-cache",
        default=None,
        help="Optional Parquet matrix cache directory for --count-matrix/--feature-matrix",
    )
    p.add_argument(
        "--build-matrix-cache",
        action="store_true",
        help="Build/update --matrix-cache from the input matrix before scanning",
    )
    p.add_argument(
        "--matrix-read-batch-size",
        type=int,
        default=20000,
        help="Rows per batch when streaming text matrices or building matrix caches",
    )
    p.add_argument(
        "--matrix-cache-layout",
        choices=["dense", "sparse"],
        default="dense",
        help="Storage layout when building --matrix-cache",
    )
    p.add_argument(
        "--include-orthogroups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include flat OrthoFinder orthogroup count features",
    )
    p.add_argument(
        "--include-hogs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OrthoFinder HOG features when using --orthofinder-results",
    )
    p.add_argument(
        "--include-duplications",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include event-level and OG-level duplication features",
    )
    p.add_argument(
        "--include-xenologs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include putative xenolog burden features",
    )
    p.add_argument(
        "--hog-prune-similarity",
        type=float,
        default=0.95,
        help="Jaccard similarity threshold for phenotype-blind HOG pruning",
    )
    p.add_argument(
        "--hog-max-per-parent",
        type=int,
        default=0,
        help="Maximum HOG representatives per parent orthogroup after pruning (0=unlimited)",
    )
    p.add_argument(
        "--hog-levels",
        default="auto",
        help="HOG levels to scan: auto (first/root-level file), all, or comma-separated levels such as N1,N25",
    )
    p.add_argument("--ridge-lambda", type=float, default=0.25)
    p.add_argument("--neff-threshold", type=float, default=15.0)
    p.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
        help=(
            "Solver backend; auto uses exact PQL below --max-pql-dim and PC/ridge above it. "
            "reverse_score/pc_score use a fast trait-as-response tier-1 score screen."
        ),
    )
    p.add_argument(
        "--max-pql-dim",
        type=int,
        default=512,
        help="Maximum dense PQL parameter dimension before auto uses scalable PC/ridge",
    )
    p.add_argument(
        "--screen-batch-size",
        type=int,
        default=200,
        help="Feature rows per vectorized reverse_score/pc_score batch",
    )
    p.add_argument("--pql-iterations", type=int, default=3)
    p.add_argument("--solver-maxiter", type=int, default=1000)
    p.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
        help="When to run Bernoulli Firth refits for exact PQL fits",
    )
    p.add_argument("--firth-max-iter", type=int, default=25)
    p.add_argument("--firth-tol", type=float, default=1e-5)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument(
        "--auto-rho",
        action="store_true",
        help="Auto-tune rho_blend to the minimum value achieving target n_eff (ignores --rho-blend)",
    )
    p.add_argument(
        "--pad-length",
        type=int,
        default=0,
        help="Pad inputs to this many species for JAX compilation (0=auto)",
    )
    p.add_argument(
        "--chunk-index",
        type=int,
        default=0,
        help="0-based chunk index for parallel array jobs (requires --n-chunks > 1)",
    )
    p.add_argument(
        "--n-chunks",
        type=int,
        default=1,
        help="Total number of chunks; split count-matrix rows evenly across chunks",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Write a checkpoint CSV every N rows (0=disable); protects against job timeout",
    )
    p.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional explicit checkpoint CSV path; default writes under ./checkpoints/",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="If a checkpoint CSV exists, skip OGs already in it and continue from there",
    )
    p.add_argument("--out-csv", default="genome_wide_stats.csv")
    p.add_argument(
        "--out-format",
        choices=["csv", "parquet", "both"],
        default="csv",
        help="Choose CSV, Parquet, or both for the genome-wide stats output",
    )
    p.add_argument("--out-meta", default="solver_meta.json")
    return p


if __name__ == "__main__":
    import os, sys, io

    # Use line-buffered stdout: avoids blocking on WekaFS I/O stalls (flush=True blocks
    # indefinitely when the filesystem is unresponsive; buffered writes coalesce I/O).
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
    import jax

    _jax_cache = os.path.expanduser("~/.jax_cache")
    os.makedirs(_jax_cache, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", _jax_cache)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)
    print(f"[solver] JAX persistent cache: {_jax_cache}")
    main(build_parser().parse_args())
