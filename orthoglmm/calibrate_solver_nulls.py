"""Solver-permutation null generation helpers for calibration."""

from __future__ import annotations

import numpy as np

from orthoglmm.nulls import (
    is_binary_trait,
    simulate_liability_threshold_nulls,
    simulate_rank_matched_nulls,
)


def permute_within_blocks(
    values: np.ndarray, blocks: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    out = np.asarray(values, float).copy()
    for block in blocks:
        block = np.asarray(block, dtype=int)
        if block.size > 1:
            out[block] = rng.permutation(out[block])
    return out


def clade_permutation_indices(
    n_items: int,
    blocks: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    perm_idx = np.arange(int(n_items), dtype=int)
    for block in blocks:
        block = np.asarray(block, dtype=int)
        if block.size > 1:
            perm_idx[block] = rng.permutation(perm_idx[block])
    return perm_idx


def resolve_solver_null_scheme(scheme: str, phenotype: np.ndarray) -> str:
    scheme = str(scheme).strip().lower()
    if scheme == "phylo_matched":
        return "liability" if is_binary_trait(phenotype) else "rank_match"
    return scheme


def resolve_solver_null_binning(binning: str, resolved_scheme: str) -> str:
    binning = str(binning).strip().lower()
    if binning != "auto":
        return binning
    if resolved_scheme == "fixed_trait_clade":
        return "hybrid"
    if resolved_scheme in {"liability", "rank_match"}:
        return "matched"
    return "global"


def is_response_null_scheme(resolved_scheme: str) -> bool:
    return resolved_scheme == "fixed_trait_clade"


def generate_solver_null_batch(
    *,
    prep: dict,
    resolved_scheme: str,
    n_null: int,
    lam_hat: float,
    clade_blocks: list[np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    phenotype = np.asarray(prep["phenotype"], float)
    if n_null <= 0:
        return np.empty((0, phenotype.size), dtype=float)
    if resolved_scheme == "iid":
        return np.vstack([rng.permutation(phenotype) for _ in range(n_null)]).astype(
            float
        )
    if resolved_scheme == "clade":
        if clade_blocks is None:
            raise ValueError(
                "--species-tree is required for --solver-null-scheme clade"
            )
        return np.vstack(
            [
                permute_within_blocks(phenotype, clade_blocks, rng)
                for _ in range(n_null)
            ]
        ).astype(float)
    if resolved_scheme == "liability":
        return simulate_liability_threshold_nulls(
            phenotype,
            np.asarray(prep["phylo_cov"], float),
            lam_hat,
            n_null,
            rng,
        )
    if resolved_scheme == "rank_match":
        return simulate_rank_matched_nulls(
            phenotype,
            np.asarray(prep["phylo_cov"], float),
            lam_hat,
            n_null,
            rng,
        )
    raise ValueError(f"Unsupported solver null scheme: {resolved_scheme}")


def generate_solver_response_permutation_indices(
    *,
    n_species: int,
    resolved_scheme: str,
    n_null: int,
    clade_blocks: list[np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray | None:
    if not is_response_null_scheme(resolved_scheme):
        return None
    if n_null <= 0:
        return np.empty((0, int(n_species)), dtype=int)
    if resolved_scheme == "fixed_trait_clade":
        if clade_blocks is None:
            raise ValueError(
                "--species-tree is required for --solver-null-scheme fixed_trait_clade"
            )
        return np.vstack(
            [
                clade_permutation_indices(n_species, clade_blocks, rng)
                for _ in range(n_null)
            ]
        ).astype(int)
    raise ValueError(f"Unsupported solver response null scheme: {resolved_scheme}")
