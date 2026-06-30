"""Null permutation helpers for internal-node scans."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from orthoglmm.node_scan_fit import scan_candidate_matrix
from orthoglmm.node_scan_screen import select_candidate_subset
from orthoglmm.node_scan_types import NodeCandidate, NodeScanConfig


def permute_candidate_matrix(
    z_matrix: np.ndarray, blocks: list[Sequence[int]], rng: np.random.Generator
) -> np.ndarray:
    perm_idx = np.arange(z_matrix.shape[0], dtype=int)
    for block in blocks:
        idx = np.asarray(block, dtype=int)
        if idx.size > 1:
            perm_idx[idx] = rng.permutation(perm_idx[idx])
    return z_matrix[perm_idx, :]


def stable_seed(label: str, seed: int) -> int:
    label_seed = int.from_bytes(
        hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little"
    )
    return int(seed) ^ label_seed


def _permuted_candidates(
    candidates: list[NodeCandidate], z_perm: np.ndarray
) -> list[NodeCandidate]:
    return [
        NodeCandidate(
            c.node_id,
            c.species,
            z_perm[:, j].astype(bool),
            int(np.sum(z_perm[:, j])),
            int(z_perm.shape[0] - np.sum(z_perm[:, j])),
        )
        for j, c in enumerate(candidates)
    ]


def _selected_permuted_matrix(
    candidates: list[NodeCandidate],
    perm_candidates: list[NodeCandidate],
    z_perm: np.ndarray,
) -> np.ndarray:
    id_to_col = {c.node_id: j for j, c in enumerate(candidates)}
    return np.column_stack([z_perm[:, id_to_col[c.node_id]] for c in perm_candidates])


def null_max_stats(
    *,
    candidates: list[NodeCandidate],
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
    blocks: list[Sequence[int]],
    base_seed: int,
    perm_indices: Sequence[int] | None = None,
    locked_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if perm_indices is None:
        perm_idx_arr = np.arange(int(config.node_null_perms), dtype=int)
    else:
        perm_idx_arr = np.asarray(list(perm_indices), dtype=int)

    out = np.full(perm_idx_arr.shape[0], np.nan, dtype=float)
    for out_i, b in enumerate(perm_idx_arr):
        rng = np.random.default_rng(int(base_seed) ^ (int(b) * 0x9E3779B1))
        z_perm = permute_candidate_matrix(z_matrix, blocks, rng)
        perm_candidates = _permuted_candidates(candidates, z_perm)
        perm_candidates = select_candidate_subset(perm_candidates, y_subset, config)
        if not perm_candidates:
            out[out_i] = 0.0
            continue
        z_keep = _selected_permuted_matrix(candidates, perm_candidates, z_perm)
        _, out[out_i] = scan_candidate_matrix(
            candidates=perm_candidates,
            z_matrix=z_keep,
            y_subset=y_subset,
            phylo_subset=phylo_subset,
            covariates=covariates,
            weights=weights,
            config=config,
            locked_matrix=locked_matrix,
        )
    return out, perm_idx_arr
