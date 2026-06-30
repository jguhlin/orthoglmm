"""Deterministic internal-node clade enrichment scans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import json
import multiprocessing as mp
import os
from typing import Sequence
import warnings

import dendropy
import numpy as np
import pandas as pd

from orthoglmm.pipeline_io import load_prep_bundle
from orthoglmm.species_labels import match_species_from_label, normalize_species_label
from orthoglmm.statistics import bh_fdr, max_stat_empirical_p


NODE_NULL_COLUMNS = [
    "orthogroup_id",
    "phase",
    "step",
    "perm_index",
    "t_null",
    "t_obs",
    "node_null_task",
    "node_null_shard_index",
    "node_null_n_shards",
]


def node_solver_strategy(config: "NodeScanConfig") -> str:
    backend = str(config.node_solver_backend)
    firth = "firth" if bool(config.node_use_firth) else "no_firth"
    return f"{backend}_pql_{firth}_guard"


@dataclass
class NodeScanConfig:
    min_clade_size: int = 3
    min_out_size: int = 10
    min_total_positives: int = 2
    node_prefilter_topk: int = 0
    node_prefilter_min_abs_score: float = 0.0
    node_screen_backend: str = "jax-ridge"
    node_screen_topk: int = 64
    node_screen_ridge_lambda: float = 1.0
    node_screen_irls_steps: int = 8
    node_screen_pad_nodes: int = 0
    node_prune_similarity: float = 0.95
    node_null_perms: int = 200
    clade_blocks: int = 16
    ridge_lambda: float = 0.05
    focal_ridge_lambda: float = 1e-4
    neff_threshold: float = 15.0
    rho_blend: float = 0.0
    pad_length: int | None = None
    node_solver_backend: str = "auto"
    node_use_firth: bool = True
    node_pql_iterations: int = 3
    node_solver_maxiter: int = 1000
    node_max_pql_dim: int = 512
    seed: int = 0
    run_stepwise: bool = True
    stepwise_alpha: float = 0.05
    max_origins: int = 3


@dataclass
class NodeCandidate:
    node_id: int
    species: tuple[str, ...]
    mask: np.ndarray
    n_in: int
    n_out: int


@dataclass
class _GeneTreeScanData:
    og_id: str
    carrier_indices: np.ndarray
    carrier_species: list[str]
    y_subset: np.ndarray
    phylo_subset: np.ndarray
    covariates: np.ndarray | None
    weights: np.ndarray | None
    eligible_candidates: list[NodeCandidate]


def _leaf_label(leaf) -> str:
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def iter_gene_tree_paths(
    *, glob_expr: str | None = None, list_file: str | None = None
) -> list[Path]:
    if list_file:
        return [
            Path(line.strip())
            for line in Path(list_file).read_text().splitlines()
            if line.strip()
        ]
    if glob_expr:
        return [Path(p) for p in sorted(glob.glob(glob_expr))]
    raise ValueError("Provide gene_tree_glob or gene_tree_list")


def load_prep_npz(path: str | Path) -> dict:
    return load_prep_bundle(path)


def load_gene_tree(path: str | Path) -> dendropy.Tree:
    return dendropy.Tree.get(
        path=str(path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )


def _species_counts(
    gene_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for leaf in gene_tree.leaf_node_iter():
        sp = match_species_from_label(_leaf_label(leaf), species_list)
        if sp is not None:
            counts[sp] = counts.get(sp, 0) + 1
    return counts


def _candidate_counts(y: np.ndarray, mask: np.ndarray) -> tuple[int, int, int, int]:
    in_mask = mask.astype(bool)
    y_in = y[in_mask]
    y_out = y[~in_mask]
    p_in = int(np.sum(y_in == 1))
    p_out = int(np.sum(y_out == 1))
    q_in = int(np.sum(y_in == 0))
    q_out = int(np.sum(y_out == 0))
    return p_in, p_out, q_in, q_out


def build_node_candidates(
    gene_tree: dendropy.Tree,
    carrier_species: Sequence[str],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> list[NodeCandidate]:
    species_to_idx = {sp: i for i, sp in enumerate(carrier_species)}
    candidates: list[NodeCandidate] = []
    node_species: dict[object, frozenset[str]] = {}
    node_id = 0
    for node in gene_tree.postorder_node_iter():
        if node.is_leaf():
            sp = match_species_from_label(_leaf_label(node), carrier_species)
            node_species[node] = (
                frozenset([sp]) if sp in species_to_idx else frozenset()
            )
            continue
        species_set: set[str] = set()
        for child in node.child_node_iter():
            species_set.update(node_species.get(child, frozenset()))
        node_species[node] = frozenset(species_set)
        node_id += 1
        species = sorted(species_set)
        if not species:
            continue
        mask = np.zeros(len(carrier_species), dtype=bool)
        for sp in species:
            mask[species_to_idx[sp]] = True
        n_in = int(mask.sum())
        n_out = int(mask.size - n_in)
        if n_in < config.min_clade_size or n_out < config.min_out_size:
            continue
        p_in, p_out, q_in, q_out = _candidate_counts(y_subset, mask)
        if (p_in + p_out) < config.min_total_positives:
            continue
        if (q_in + q_out) < 1:
            continue
        candidates.append(
            NodeCandidate(
                node_id=node_id,
                species=tuple(species),
                mask=mask,
                n_in=n_in,
                n_out=n_out,
            )
        )
    return candidates


def _raw_abs_score(y: np.ndarray, mask: np.ndarray) -> float:
    mask = mask.astype(bool)
    n1 = int(mask.sum())
    n0 = int(mask.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.0
    y1 = y[mask]
    y0 = y[~mask]
    p1 = float(np.mean(y1))
    p0 = float(np.mean(y0))
    p = (p1 * n1 + p0 * n0) / float(n1 + n0)
    denom = max(p * (1.0 - p) * (1.0 / n1 + 1.0 / n0), 1e-12)
    return float(abs((p1 - p0) / np.sqrt(denom)))


def prune_redundant_candidates(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    *,
    similarity: float,
) -> list[NodeCandidate]:
    similarity = float(similarity)
    if similarity <= 0.0 or similarity > 1.0 or len(candidates) <= 1:
        return candidates
    order = sorted(
        range(len(candidates)),
        key=lambda i: _raw_abs_score(y_subset, candidates[i].mask),
        reverse=True,
    )
    kept: list[int] = []
    for idx in order:
        mask = candidates[idx].mask
        redundant = False
        for kept_idx in kept:
            other = candidates[kept_idx].mask
            same = float(np.mean(mask == other))
            if same >= similarity:
                redundant = True
                break
        if not redundant:
            kept.append(idx)
    kept_set = set(kept)
    return [cand for i, cand in enumerate(candidates) if i in kept_set]


def _raw_prefilter_candidates(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> list[NodeCandidate]:
    if not candidates:
        return []
    scored = [(cand, _raw_abs_score(y_subset, cand.mask)) for cand in candidates]
    min_score = float(config.node_prefilter_min_abs_score or 0.0)
    if min_score > 0.0:
        scored = [(cand, score) for cand, score in scored if score >= min_score]
    topk = int(config.node_prefilter_topk or 0)
    if topk > 0 and len(scored) > topk:
        scored.sort(key=lambda item: item[1], reverse=True)
        scored = scored[:topk]
    return [cand for cand, _score in scored]


_JAX_SCREEN_FN = None
_CLADE_BLOCK_CACHE: dict[
    tuple[str, int | None, int, tuple[str, ...]], list[list[int]]
] = {}


def _next_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _get_jax_screen_fn():
    """Lazily build the JAX screen function so importing this module stays JAX-free."""

    global _JAX_SCREEN_FN
    if _JAX_SCREEN_FN is not None:
        return _JAX_SCREEN_FN

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    @jax.jit
    def _screen(z_matrix, y, active, ridge_lambda, irls_steps):
        # z_matrix is (n_species, n_nodes_padded); all node columns are binary.
        z = z_matrix
        y_col = y[:, None]
        beta0 = jnp.zeros((z.shape[1],), dtype=jnp.float64)
        beta1 = jnp.zeros((z.shape[1],), dtype=jnp.float64)

        def body_fn(_i, state):
            b0, b1 = state
            eta = jnp.clip(b0[None, :] + z * b1[None, :], -30.0, 30.0)
            p = jax.nn.sigmoid(eta)
            w = jnp.clip(p * (1.0 - p), 1e-8, 0.25)
            r = y_col - p
            h00 = jnp.sum(w, axis=0)
            h01 = jnp.sum(w * z, axis=0)
            h11 = jnp.sum(w * z * z, axis=0) + ridge_lambda
            g0 = jnp.sum(r, axis=0)
            g1 = jnp.sum(r * z, axis=0) - ridge_lambda * b1
            det = jnp.maximum(h00 * h11 - h01 * h01, 1e-12)
            step0 = (h11 * g0 - h01 * g1) / det
            step1 = (-h01 * g0 + h00 * g1) / det
            return b0 + step0, b1 + step1

        beta0, beta1 = jax.lax.fori_loop(0, irls_steps, body_fn, (beta0, beta1))
        eta = jnp.clip(beta0[None, :] + z * beta1[None, :], -30.0, 30.0)
        p = jax.nn.sigmoid(eta)
        w = jnp.clip(p * (1.0 - p), 1e-8, 0.25)
        h00 = jnp.sum(w, axis=0)
        h01 = jnp.sum(w * z, axis=0)
        h11 = jnp.sum(w * z * z, axis=0) + ridge_lambda
        det = jnp.maximum(h00 * h11 - h01 * h01, 1e-12)
        se = jnp.sqrt(jnp.maximum(h00 / det, 1e-12))
        z_score = beta1 / se
        beta1 = jnp.where(active, beta1, jnp.nan)
        se = jnp.where(active, se, jnp.nan)
        z_score = jnp.where(active, z_score, jnp.nan)
        return beta1, se, z_score

    _JAX_SCREEN_FN = _screen
    return _JAX_SCREEN_FN


def _derive_clade_blocks_cached(
    species_tree: str | Path,
    carrier_species: Sequence[str],
    target_blocks: int,
) -> list[list[int]]:
    """Return clade-shuffle blocks with a worker-local species-tree cache."""

    tree_path = Path(species_tree)
    try:
        tree_key = str(tree_path.resolve())
    except OSError:
        tree_key = str(tree_path)
    try:
        mtime_ns = tree_path.stat().st_mtime_ns
    except OSError:
        mtime_ns = None
    key = (
        tree_key,
        mtime_ns,
        int(target_blocks),
        tuple(str(s) for s in carrier_species),
    )
    cached = _CLADE_BLOCK_CACHE.get(key)
    if cached is not None:
        return cached
    blocks = _derive_clade_blocks_uncached(
        str(species_tree), carrier_species, target_blocks=int(target_blocks)
    )
    if len(_CLADE_BLOCK_CACHE) > 4096:
        _CLADE_BLOCK_CACHE.clear()
    _CLADE_BLOCK_CACHE[key] = blocks
    return blocks


def _derive_clade_blocks_uncached(
    species_tree_file: str,
    species_list: Sequence[str],
    target_blocks: int,
) -> list[list[int]]:
    from orthoglmm.permutation import derive_clade_blocks

    return derive_clade_blocks(
        species_tree_file, species_list, target_blocks=target_blocks
    )


def jax_ridge_screen_nodes(
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen many binary node masks with batched logistic ridge IRLS."""

    if z_matrix.ndim != 2:
        raise ValueError("z_matrix must be 2-D")
    n_nodes = int(z_matrix.shape[1])
    if n_nodes == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )
    pad_nodes = int(config.node_screen_pad_nodes or 0)
    if pad_nodes <= 0:
        pad_nodes = _next_power_of_two(n_nodes)
    if pad_nodes < n_nodes:
        pad_nodes = _next_power_of_two(n_nodes)

    z = np.asarray(z_matrix, dtype=float)
    if pad_nodes > n_nodes:
        z = np.pad(
            z, ((0, 0), (0, pad_nodes - n_nodes)), mode="constant", constant_values=0.0
        )
    active = np.zeros((pad_nodes,), dtype=bool)
    active[:n_nodes] = True

    import jax.numpy as jnp

    fn = _get_jax_screen_fn()
    beta, se, z_score = fn(
        jnp.asarray(z, dtype=jnp.float64),
        jnp.asarray(np.asarray(y_subset, dtype=float), dtype=jnp.float64),
        jnp.asarray(active),
        float(config.node_screen_ridge_lambda),
        int(config.node_screen_irls_steps),
    )
    return (
        np.asarray(beta[:n_nodes]),
        np.asarray(se[:n_nodes]),
        np.asarray(z_score[:n_nodes]),
    )


def select_candidates_with_screen(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> tuple[list[NodeCandidate], dict[int, dict], int]:
    """Apply raw prefilter, node-screen backend, and redundancy pruning."""

    raw_selected = _raw_prefilter_candidates(candidates, y_subset, config)
    if not raw_selected:
        return [], {}, 0

    backend = str(config.node_screen_backend or "none").lower()
    screen_meta: dict[int, dict] = {}
    if backend == "none":
        selected = raw_selected
        for rank, cand in enumerate(selected, start=1):
            screen_meta[cand.node_id] = {
                "screen_beta": float("nan"),
                "screen_se": float("nan"),
                "screen_z": float("nan"),
                "screen_rank": rank,
                "screen_selected": True,
            }
    elif backend == "jax-ridge":
        z_matrix = np.column_stack([cand.mask.astype(float) for cand in raw_selected])
        beta, se, z_score = jax_ridge_screen_nodes(z_matrix, y_subset, config)
        order = np.argsort(-np.nan_to_num(np.abs(z_score), nan=-np.inf))
        topk = int(config.node_screen_topk or 0)
        if topk > 0:
            order = order[:topk]
        selected_indices = set(int(i) for i in order if np.isfinite(z_score[int(i)]))
        for rank, idx in enumerate(order, start=1):
            cand = raw_selected[int(idx)]
            screen_meta[cand.node_id] = {
                "screen_beta": (
                    float(beta[int(idx)])
                    if np.isfinite(beta[int(idx)])
                    else float("nan")
                ),
                "screen_se": (
                    float(se[int(idx)]) if np.isfinite(se[int(idx)]) else float("nan")
                ),
                "screen_z": (
                    float(z_score[int(idx)])
                    if np.isfinite(z_score[int(idx)])
                    else float("nan")
                ),
                "screen_rank": rank,
                "screen_selected": int(idx) in selected_indices,
            }
        selected = [
            raw_selected[i] for i in range(len(raw_selected)) if i in selected_indices
        ]
    else:
        raise ValueError(
            f"Unsupported node_screen_backend: {config.node_screen_backend}"
        )

    return (
        prune_redundant_candidates(
            selected,
            y_subset,
            similarity=float(config.node_prune_similarity),
        ),
        screen_meta,
        len(raw_selected),
    )


def select_candidate_subset(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> list[NodeCandidate]:
    """Apply the calibrated candidate-selection rule used by observed/null scans."""

    selected, _meta, _n_screened = select_candidates_with_screen(
        candidates, y_subset, config
    )
    return selected


def _subset_covariates(
    prep: dict, indices: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    cols: list[np.ndarray] = []
    busco = prep.get("busco")
    if busco is not None:
        cols.append(np.asarray(busco, dtype=float).reshape(-1)[indices])
    covs = prep.get("covariates")
    if covs is not None:
        cov_arr = np.asarray(covs, dtype=float)
        if cov_arr.ndim == 1:
            cov_arr = cov_arr.reshape(-1, 1)
        cols.append(cov_arr[indices])
    out_cov = np.column_stack(cols) if cols else None
    weights = prep.get("bridge_weights")
    out_weights = (
        None
        if weights is None
        else np.asarray(weights, dtype=float).reshape(-1)[indices]
    )
    return out_cov, out_weights


def _solver_options(config: NodeScanConfig) -> SolverOptions:
    from orthoglmm.solver_types import SolverOptions

    return SolverOptions(
        ridge_lambda=float(config.ridge_lambda),
        focal_ridge_lambda=float(config.focal_ridge_lambda),
        firth_ridge_lambda=float(config.focal_ridge_lambda),
        use_firth=bool(config.node_use_firth),
        pql_iterations=int(config.node_pql_iterations),
        maxiter=int(config.node_solver_maxiter),
        max_pql_dim=int(config.node_max_pql_dim),
        solver_backend=str(config.node_solver_backend),
    )


def fit_node_membership(
    z: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    *,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
) -> dict:
    from orthoglmm.solver_robust import solve_glmm_robust

    pad_target = (
        config.pad_length
        if config.pad_length and config.pad_length > 0
        else len(y_subset)
    )
    return solve_glmm_robust(
        np.asarray(z, dtype=float),
        np.asarray(y_subset, dtype=float),
        np.asarray(phylo_subset, dtype=float),
        covariates=covariates,
        weights=weights,
        family="bernoulli",
        ridge_lambda=float(config.ridge_lambda),
        neff_threshold=float(config.neff_threshold),
        options=_solver_options(config),
        rho_blend=float(config.rho_blend),
        pad_to_n=int(pad_target),
        solver_backend=str(config.node_solver_backend),
    )


def _scan_candidate_matrix(
    *,
    candidates: list[NodeCandidate],
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    phylo_subset: np.ndarray,
    covariates: np.ndarray | None,
    weights: np.ndarray | None,
    config: NodeScanConfig,
    locked_matrix: np.ndarray | None = None,
    screen_meta: dict[int, dict] | None = None,
) -> tuple[list[dict], float]:
    rows: list[dict] = []
    best = 0.0
    for j, cand in enumerate(candidates):
        focal = z_matrix[:, j]
        cov = covariates
        if locked_matrix is not None and locked_matrix.size:
            cov = (
                locked_matrix if cov is None else np.column_stack([cov, locked_matrix])
            )
        res = fit_node_membership(
            focal,
            y_subset,
            phylo_subset,
            covariates=cov,
            weights=weights,
            config=config,
        )
        z_beta = float(res.get("z_beta", np.nan))
        stat = abs(z_beta) if np.isfinite(z_beta) else float("nan")
        beta_val = res.get("beta")
        try:
            beta_float = float(beta_val)
        except (TypeError, ValueError):
            beta_float = float("nan")
        odds_ratio = (
            float(np.exp(beta_float)) if np.isfinite(beta_float) else float("nan")
        )
        if np.isfinite(stat):
            best = max(best, stat)
        p_in, p_out, q_in, q_out = _candidate_counts(y_subset, focal.astype(bool))
        row = {
            "node_id": cand.node_id,
            "n_in": cand.n_in,
            "n_out": cand.n_out,
            "p_in": p_in,
            "p_out": p_out,
            "q_in": q_in,
            "q_out": q_out,
            "beta": beta_val,
            "se": res.get("se_beta"),
            "z_score": z_beta,
            "wald_p": res.get("wald_p"),
            "odds_ratio": odds_ratio,
            "converged": res.get("converged"),
            "solver_method": res.get("solver_method"),
            "solver_condition": res.get("solver_condition"),
            "n_eff": res.get("n_eff"),
            "node_species": ";".join(cand.species),
        }
        if screen_meta is not None:
            meta = screen_meta.get(cand.node_id, {})
            row.update(
                {
                    "screen_beta": meta.get("screen_beta"),
                    "screen_se": meta.get("screen_se"),
                    "screen_z": meta.get("screen_z"),
                    "screen_rank": meta.get("screen_rank"),
                    "screen_selected": meta.get("screen_selected"),
                }
            )
        rows.append(row)
    return rows, best


def _permute_candidate_matrix(
    z_matrix: np.ndarray, blocks: list[Sequence[int]], rng: np.random.Generator
) -> np.ndarray:
    perm_idx = np.arange(z_matrix.shape[0], dtype=int)
    for block in blocks:
        idx = np.asarray(block, dtype=int)
        if idx.size > 1:
            perm_idx[idx] = rng.permutation(perm_idx[idx])
    return z_matrix[perm_idx, :]


def _stable_seed(label: str, seed: int) -> int:
    label_seed = int.from_bytes(
        hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little"
    )
    return int(seed) ^ label_seed


def _null_max_stats(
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
        z_perm = _permute_candidate_matrix(z_matrix, blocks, rng)
        perm_candidates = [
            NodeCandidate(
                c.node_id,
                c.species,
                z_perm[:, j].astype(bool),
                int(np.sum(z_perm[:, j])),
                int(z_perm.shape[0] - np.sum(z_perm[:, j])),
            )
            for j, c in enumerate(candidates)
        ]
        perm_candidates = select_candidate_subset(perm_candidates, y_subset, config)
        if not perm_candidates:
            out[out_i] = 0.0
            continue
        keep_ids = [c.node_id for c in perm_candidates]
        id_to_col = {c.node_id: j for j, c in enumerate(candidates)}
        z_keep = np.column_stack(
            [z_perm[:, id_to_col[node_id]] for node_id in keep_ids]
        )
        _, out[out_i] = _scan_candidate_matrix(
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


def scan_gene_tree_nulls_only(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    null_perm_indices: Sequence[int] | None = None,
) -> list[dict]:
    """Generate primary max-stat null rows without refitting observed nodes."""

    tree_path = Path(tree_path)
    gene_tree = load_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    counts = _species_counts(gene_tree, species_list)
    carrier_indices = np.array(
        [i for i, sp in enumerate(species_list) if counts.get(sp, 0) > 0], dtype=int
    )
    og_id = tree_path.name.replace("_tree.txt", "").replace(".tree", "")
    if carrier_indices.size < (config.min_clade_size + config.min_out_size):
        return []

    carrier_species = [species_list[i] for i in carrier_indices]
    y_subset = np.asarray(prep["phenotype"], dtype=float).reshape(-1)[carrier_indices]
    phylo_subset = np.asarray(prep["phylo_cov"], dtype=float)[
        np.ix_(carrier_indices, carrier_indices)
    ]
    covariates, weights = _subset_covariates(prep, carrier_indices)
    eligible_candidates = build_node_candidates(
        gene_tree, carrier_species, y_subset, config
    )
    if not eligible_candidates:
        return []

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in eligible_candidates]
    )

    blocks = _derive_clade_blocks_cached(
        species_tree, carrier_species, target_blocks=int(config.clade_blocks)
    )
    null_stats, null_indices = _null_max_stats(
        candidates=eligible_candidates,
        z_matrix=z_eligible,
        y_subset=y_subset,
        phylo_subset=phylo_subset,
        covariates=covariates,
        weights=weights,
        config=config,
        blocks=blocks,
        base_seed=_stable_seed(og_id, config.seed),
        perm_indices=null_perm_indices,
    )
    return [
        {
            "orthogroup_id": og_id,
            "phase": "primary",
            "step": 1,
            "perm_index": int(perm_index),
            "t_null": float(t_null),
        }
        for perm_index, t_null in zip(null_indices, null_stats)
    ]


def _load_gene_tree_scan_data(
    tree_path: str | Path, prep: dict, config: NodeScanConfig
) -> _GeneTreeScanData:
    tree_path = Path(tree_path)
    gene_tree = load_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    counts = _species_counts(gene_tree, species_list)
    carrier_indices = np.array(
        [i for i, sp in enumerate(species_list) if counts.get(sp, 0) > 0], dtype=int
    )
    carrier_species = [species_list[i] for i in carrier_indices]
    y_subset = np.asarray(prep["phenotype"], dtype=float).reshape(-1)[carrier_indices]
    phylo_subset = np.asarray(prep["phylo_cov"], dtype=float)[
        np.ix_(carrier_indices, carrier_indices)
    ]
    covariates, weights = _subset_covariates(prep, carrier_indices)
    return _GeneTreeScanData(
        og_id=tree_path.name.replace("_tree.txt", "").replace(".tree", ""),
        carrier_indices=carrier_indices,
        carrier_species=carrier_species,
        y_subset=y_subset,
        phylo_subset=phylo_subset,
        covariates=covariates,
        weights=weights,
        eligible_candidates=build_node_candidates(
            gene_tree, carrier_species, y_subset, config
        ),
    )


def _empty_scan_result(summary: dict, include_null_rows: bool):
    if include_null_rows:
        return summary, [], [], []
    return summary, [], []


def _disjoint_candidates(
    candidates: list[NodeCandidate], locked_masks: list[np.ndarray]
) -> list[NodeCandidate]:
    if not locked_masks:
        return candidates
    out: list[NodeCandidate] = []
    for cand in candidates:
        mask = cand.mask.astype(bool)
        if all(not np.any(mask & locked.astype(bool)) for locked in locked_masks):
            out.append(cand)
    return out


def _selected_candidate_matrix(
    eligible_candidates: list[NodeCandidate],
    candidates: list[NodeCandidate],
    z_eligible: np.ndarray,
) -> np.ndarray:
    selected_ids = {cand.node_id for cand in candidates}
    selected_cols = [
        i for i, cand in enumerate(eligible_candidates) if cand.node_id in selected_ids
    ]
    return z_eligible[:, selected_cols]


def _best_row_by_abs_z(rows: list[dict]) -> dict:
    return max(
        rows,
        key=lambda r: (
            abs(float(r["z_score"])) if np.isfinite(float(r["z_score"])) else -1.0
        ),
    )


def _primary_null_rows(
    og_id: str,
    t_obs: float,
    null_indices: np.ndarray,
    null_stats: np.ndarray,
) -> list[dict]:
    return [
        {
            "orthogroup_id": og_id,
            "phase": "primary",
            "step": 1,
            "perm_index": int(perm_index),
            "t_null": float(t_null),
            "t_obs": float(t_obs),
        }
        for perm_index, t_null in zip(null_indices, null_stats)
    ]


def _primary_summary(
    *,
    data: _GeneTreeScanData,
    candidates: list[NodeCandidate],
    n_nodes_screened: int,
    t_obs: float,
    p_scan: float,
    best_row: dict,
    config: NodeScanConfig,
) -> dict:
    return {
        "orthogroup_id": data.og_id,
        "status": "ok",
        "n_carriers": int(data.carrier_indices.size),
        "n_nodes_eligible": int(len(data.eligible_candidates)),
        "n_nodes_screened": int(n_nodes_screened),
        "n_nodes_tested": int(len(candidates)),
        "t_obs": float(t_obs),
        "p_scan": float(p_scan),
        "best_node_id": best_row.get("node_id"),
        "best_node_z": best_row.get("z_score"),
        "best_node_beta": best_row.get("beta"),
        "best_node_n_in": best_row.get("n_in"),
        "best_node_p_in": best_row.get("p_in"),
        "best_node_p_out": best_row.get("p_out"),
        "null_perms": int(config.node_null_perms),
        "min_p_resolution": float(1.0 / (1.0 + int(config.node_null_perms))),
        "solver_strategy": node_solver_strategy(config),
        "node_solver_backend": str(config.node_solver_backend),
        "node_use_firth": bool(config.node_use_firth),
        "node_pql_iterations": int(config.node_pql_iterations),
        "node_solver_maxiter": int(config.node_solver_maxiter),
        "node_max_pql_dim": int(config.node_max_pql_dim),
        "node_screen_backend": str(config.node_screen_backend),
        "node_screen_topk": int(config.node_screen_topk),
    }


def _run_stepwise_scan(
    *,
    data: _GeneTreeScanData,
    best_row: dict,
    blocks: list[Sequence[int]],
    config: NodeScanConfig,
) -> list[dict]:
    candidate_by_id = {cand.node_id: cand for cand in data.eligible_candidates}
    locked_masks: list[np.ndarray] = [
        np.asarray(candidate_by_id[int(best_row["node_id"])].mask, dtype=float)
    ]
    locked_ids: list[int] = [int(best_row["node_id"])]
    step_rows: list[dict] = []
    for step in range(2, int(config.max_origins) + 1):
        remaining_eligible = _disjoint_candidates(
            data.eligible_candidates, locked_masks
        )
        remaining_eligible = [
            c for c in remaining_eligible if c.node_id not in locked_ids
        ]
        remaining = select_candidate_subset(remaining_eligible, data.y_subset, config)
        if not remaining:
            break
        z_remaining = np.column_stack([c.mask.astype(float) for c in remaining])
        z_remaining_eligible = np.column_stack(
            [c.mask.astype(float) for c in remaining_eligible]
        )
        locked_matrix = np.column_stack(locked_masks)
        rows_step, t_step = _scan_candidate_matrix(
            candidates=remaining,
            z_matrix=z_remaining,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            locked_matrix=locked_matrix,
        )
        null_step, _null_step_indices = _null_max_stats(
            candidates=remaining_eligible,
            z_matrix=z_remaining_eligible,
            y_subset=data.y_subset,
            phylo_subset=data.phylo_subset,
            covariates=data.covariates,
            weights=data.weights,
            config=config,
            blocks=blocks,
            base_seed=_stable_seed(f"{data.og_id}:step:{step}", config.seed),
            locked_matrix=locked_matrix,
        )
        p_step = max_stat_empirical_p(t_step, null_step)
        best_step = _best_row_by_abs_z(rows_step)
        accepted = bool(np.isfinite(p_step) and p_step <= float(config.stepwise_alpha))
        step_rows.append(
            {
                "orthogroup_id": data.og_id,
                "step": step,
                "node_id": best_step.get("node_id"),
                "t_obs": float(t_step),
                "p_scan": float(p_step),
                "z_score": best_step.get("z_score"),
                "beta": best_step.get("beta"),
                "locked_node_ids": ";".join(map(str, locked_ids)),
                "n_remaining_nodes": int(len(remaining)),
                "accepted": accepted,
            }
        )
        if not accepted:
            break
        node_id = int(best_step["node_id"])
        locked_ids.append(node_id)
        locked_masks.append(candidate_by_id[node_id].mask.astype(float))
    return step_rows


def scan_gene_tree(
    tree_path: str | Path,
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    *,
    null_perm_indices: Sequence[int] | None = None,
    include_null_rows: bool = False,
) -> (
    tuple[dict, list[dict], list[dict]]
    | tuple[dict, list[dict], list[dict], list[dict]]
):
    data = _load_gene_tree_scan_data(tree_path, prep, config)
    if data.carrier_indices.size < (config.min_clade_size + config.min_out_size):
        summary = {
            "orthogroup_id": data.og_id,
            "status": "skipped",
            "skip_reason": "not_enough_carrier_species",
            "n_carriers": int(data.carrier_indices.size),
        }
        return _empty_scan_result(summary, include_null_rows)

    candidates, screen_meta, n_nodes_screened = select_candidates_with_screen(
        data.eligible_candidates, data.y_subset, config
    )
    if not data.eligible_candidates or not candidates:
        summary = {
            "orthogroup_id": data.og_id,
            "status": "skipped",
            "skip_reason": "no_testable_nodes",
            "n_carriers": int(data.carrier_indices.size),
            "n_nodes_eligible": int(len(data.eligible_candidates)),
        }
        return _empty_scan_result(summary, include_null_rows)

    z_eligible = np.column_stack(
        [cand.mask.astype(float) for cand in data.eligible_candidates]
    )
    z_matrix = _selected_candidate_matrix(
        data.eligible_candidates, candidates, z_eligible
    )
    node_rows, t_obs = _scan_candidate_matrix(
        candidates=candidates,
        z_matrix=z_matrix,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        screen_meta=screen_meta,
    )

    blocks = _derive_clade_blocks_cached(
        species_tree, data.carrier_species, target_blocks=int(config.clade_blocks)
    )
    base_seed = _stable_seed(data.og_id, config.seed)
    null_stats, null_indices = _null_max_stats(
        candidates=data.eligible_candidates,
        z_matrix=z_eligible,
        y_subset=data.y_subset,
        phylo_subset=data.phylo_subset,
        covariates=data.covariates,
        weights=data.weights,
        config=config,
        blocks=blocks,
        base_seed=base_seed,
        perm_indices=null_perm_indices,
    )
    p_scan = max_stat_empirical_p(t_obs, null_stats)
    null_rows = _primary_null_rows(data.og_id, t_obs, null_indices, null_stats)
    best_row = _best_row_by_abs_z(node_rows)
    summary = _primary_summary(
        data=data,
        candidates=candidates,
        n_nodes_screened=n_nodes_screened,
        t_obs=t_obs,
        p_scan=p_scan,
        best_row=best_row,
        config=config,
    )
    for row in node_rows:
        row["orthogroup_id"] = data.og_id
        row["p_scan"] = float(p_scan)

    step_rows: list[dict] = []
    if (
        config.run_stepwise
        and np.isfinite(p_scan)
        and p_scan <= float(config.stepwise_alpha)
    ):
        step_rows = _run_stepwise_scan(
            data=data, best_row=best_row, blocks=blocks, config=config
        )

    if include_null_rows:
        return summary, node_rows, step_rows, null_rows
    return summary, node_rows, step_rows


_NODE_SCAN_WORKER_CTX: dict | None = None


def _node_scan_worker_init(
    prep: dict,
    species_tree: str,
    config: NodeScanConfig,
    null_perm_indices: np.ndarray | None,
    include_null_rows: bool,
    nulls_only: bool,
    worker_threads: int,
) -> None:
    threads = max(1, int(worker_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("JAX_NUM_THREADS", str(threads))
    prev_xla = os.environ.get("XLA_FLAGS", "").strip()
    eigen_flag = (
        f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={threads}"
    )
    if "intra_op_parallelism_threads" not in prev_xla:
        os.environ["XLA_FLAGS"] = (
            prev_xla + (" " if prev_xla else "") + eigen_flag
        ).strip()
    global _NODE_SCAN_WORKER_CTX
    _NODE_SCAN_WORKER_CTX = {
        "prep": prep,
        "species_tree": species_tree,
        "config": config,
        "null_perm_indices": null_perm_indices,
        "include_null_rows": include_null_rows,
        "nulls_only": nulls_only,
    }


def _node_scan_worker(path: str) -> tuple[dict, list[dict], list[dict], list[dict]]:
    if _NODE_SCAN_WORKER_CTX is None:
        raise RuntimeError("node scan worker was not initialized")
    if _NODE_SCAN_WORKER_CTX["nulls_only"]:
        nulls = scan_gene_tree_nulls_only(
            path,
            _NODE_SCAN_WORKER_CTX["prep"],
            _NODE_SCAN_WORKER_CTX["species_tree"],
            _NODE_SCAN_WORKER_CTX["config"],
            null_perm_indices=_NODE_SCAN_WORKER_CTX["null_perm_indices"],
        )
        return {}, [], [], nulls
    result = scan_gene_tree(
        path,
        _NODE_SCAN_WORKER_CTX["prep"],
        _NODE_SCAN_WORKER_CTX["species_tree"],
        _NODE_SCAN_WORKER_CTX["config"],
        null_perm_indices=_NODE_SCAN_WORKER_CTX["null_perm_indices"],
        include_null_rows=_NODE_SCAN_WORKER_CTX["include_null_rows"],
    )
    if _NODE_SCAN_WORKER_CTX["include_null_rows"]:
        summary, nodes, steps, nulls = result
        return summary, nodes, steps, nulls
    summary, nodes, steps = result
    return summary, nodes, steps, []


def _run_scan_paths(
    *,
    paths: Sequence[Path],
    prep: dict,
    species_tree: str | Path,
    config: NodeScanConfig,
    workers: int,
    null_perm_indices: np.ndarray | None = None,
    include_null_rows: bool = False,
    worker_threads: int = 1,
    nulls_only: bool = False,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    summary_rows: list[dict] = []
    node_rows: list[dict] = []
    step_rows: list[dict] = []
    null_rows: list[dict] = []
    workers = max(1, int(workers))
    if workers == 1 or len(paths) <= 1:
        for path in paths:
            if nulls_only:
                null_rows.extend(
                    scan_gene_tree_nulls_only(
                        path,
                        prep,
                        species_tree,
                        config,
                        null_perm_indices=null_perm_indices,
                    )
                )
                continue
            result = scan_gene_tree(
                path,
                prep,
                species_tree,
                config,
                null_perm_indices=null_perm_indices,
                include_null_rows=include_null_rows,
            )
            if include_null_rows:
                summary, nodes, steps, nulls = result
            else:
                summary, nodes, steps = result
                nulls = []
            summary_rows.append(summary)
            node_rows.extend(nodes)
            step_rows.extend(steps)
            null_rows.extend(nulls)
        return summary_rows, node_rows, step_rows, null_rows

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_node_scan_worker_init,
        initargs=(
            prep,
            str(species_tree),
            config,
            null_perm_indices,
            include_null_rows,
            bool(nulls_only),
            int(worker_threads),
        ),
    ) as pool:
        for summary, nodes, steps, nulls in pool.map(
            _node_scan_worker, [str(p) for p in paths]
        ):
            if summary:
                summary_rows.append(summary)
            node_rows.extend(nodes)
            step_rows.extend(steps)
            null_rows.extend(nulls)
    return summary_rows, node_rows, step_rows, null_rows


def run_node_scan(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    config = config or NodeScanConfig()
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    summary_rows, node_rows, step_rows, _null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )

    summary_df = pd.DataFrame(summary_rows)
    if "p_scan" in summary_df.columns:
        ok = summary_df["p_scan"].to_numpy(dtype=float, na_value=np.nan)
        summary_df["q_scan_bh"] = bh_fdr(ok)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_summary.csv"),
        "nodes": out_prefix.with_suffix(".node_scan_nodes.csv"),
        "steps": out_prefix.with_suffix(".node_scan_steps.csv"),
        "meta": out_prefix.with_suffix(".node_scan_meta.json"),
    }
    summary_df.to_csv(outputs["summary"], index=False)
    pd.DataFrame(node_rows).to_csv(outputs["nodes"], index=False)
    pd.DataFrame(step_rows).to_csv(outputs["steps"], index=False)
    meta = {
        "config": config.__dict__,
        "n_gene_trees": len(paths),
        "workers": int(workers),
        "species_tree": str(species_tree),
        "prep_npz": str(prep_npz),
        "solver_strategy": node_solver_strategy(config),
        "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
    }
    outputs["meta"].write_text(json.dumps(meta, indent=2))
    return outputs


def _shard_perm_indices(total: int, shard_index: int, n_shards: int) -> np.ndarray:
    total = int(total)
    shard_index = int(shard_index)
    n_shards = int(n_shards)
    if total < 0:
        raise ValueError("total permutations must be non-negative")
    if n_shards <= 0:
        raise ValueError("n_shards must be > 0")
    if shard_index < 0 or shard_index >= n_shards:
        raise ValueError("shard_index must be in [0, n_shards)")
    return np.array([i for i in range(total) if i % n_shards == shard_index], dtype=int)


def run_node_scan_fit_shard(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    shard_index: int,
    n_shards: int,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    """Fit one primary-node null shard.

    Stepwise convergence is intentionally disabled here because secondary scans
    depend on the final primary max-statistic p-value after all null shards have
    been combined.
    """

    config = config or NodeScanConfig()
    if config.run_stepwise:
        raise ValueError(
            "Sharded node-scan fit/apply currently supports the primary scan only; pass --no-run-stepwise"
        )
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    perm_indices = _shard_perm_indices(config.node_null_perms, shard_index, n_shards)
    summary_rows, node_rows, _step_rows, null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
        null_perm_indices=perm_indices,
        include_null_rows=True,
    )
    for summary in summary_rows:
        summary["node_null_task"] = "fit"
        summary["node_null_shard_index"] = int(shard_index)
        summary["node_null_n_shards"] = int(n_shards)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_observed.csv"),
        "nodes": out_prefix.with_suffix(".node_scan_nodes.csv"),
        "nulls": out_prefix.with_suffix(".node_scan_nulls.csv"),
        "meta": out_prefix.with_suffix(".node_scan_fit_meta.json"),
    }
    pd.DataFrame(summary_rows).to_csv(outputs["summary"], index=False)
    pd.DataFrame(node_rows).to_csv(outputs["nodes"], index=False)
    pd.DataFrame(null_rows, columns=NODE_NULL_COLUMNS).to_csv(
        outputs["nulls"], index=False
    )
    outputs["meta"].write_text(
        json.dumps(
            {
                "config": config.__dict__,
                "n_gene_trees": len(paths),
                "workers": int(workers),
                "species_tree": str(species_tree),
                "prep_npz": str(prep_npz),
                "node_null_task": "fit",
                "node_null_shard_index": int(shard_index),
                "node_null_n_shards": int(n_shards),
                "perm_indices": [int(x) for x in perm_indices],
                "solver_strategy": node_solver_strategy(config),
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs


def run_node_scan_null_shard(
    *,
    prep_npz: str | Path,
    species_tree: str | Path,
    out_prefix: str | Path,
    shard_index: int,
    n_shards: int,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    config: NodeScanConfig | None = None,
    workers: int = 1,
    worker_threads: int = 1,
) -> dict[str, Path]:
    """Fit one primary-node null shard without recomputing observed node scans."""

    config = config or NodeScanConfig()
    if config.run_stepwise:
        raise ValueError(
            "Null-only node-scan shards support the primary scan only; pass --no-run-stepwise"
        )
    prep = load_prep_npz(prep_npz)
    paths = iter_gene_tree_paths(glob_expr=gene_tree_glob, list_file=gene_tree_list)
    perm_indices = _shard_perm_indices(config.node_null_perms, shard_index, n_shards)
    _summary_rows, _node_rows, _step_rows, null_rows = _run_scan_paths(
        paths=paths,
        prep=prep,
        species_tree=species_tree,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
        null_perm_indices=perm_indices,
        include_null_rows=True,
        nulls_only=True,
    )
    for row in null_rows:
        row["node_null_task"] = "fit-nulls"
        row["node_null_shard_index"] = int(shard_index)
        row["node_null_n_shards"] = int(n_shards)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "nulls": out_prefix.with_suffix(".node_scan_nulls.csv"),
        "meta": out_prefix.with_suffix(".node_scan_nulls_meta.json"),
    }
    pd.DataFrame(null_rows, columns=NODE_NULL_COLUMNS).to_csv(
        outputs["nulls"], index=False
    )
    outputs["meta"].write_text(
        json.dumps(
            {
                "config": config.__dict__,
                "n_gene_trees": len(paths),
                "workers": int(workers),
                "species_tree": str(species_tree),
                "prep_npz": str(prep_npz),
                "node_null_task": "fit-nulls",
                "node_null_shard_index": int(shard_index),
                "node_null_n_shards": int(n_shards),
                "perm_indices": [int(x) for x in perm_indices],
                "solver_strategy": node_solver_strategy(config),
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs


def _expand_input_paths(patterns: Sequence[str | Path]) -> list[Path]:
    out: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if matches:
            out.extend(Path(p) for p in matches)
        else:
            out.append(Path(pattern))
    return out


def run_node_scan_apply_shards(
    *,
    observed_summary: str | Path,
    node_null_inputs: Sequence[str | Path],
    out_prefix: str | Path,
) -> dict[str, Path]:
    """Combine primary-node null shards and recompute scan-adjusted p-values."""

    summary_df = pd.read_csv(observed_summary)
    null_paths = _expand_input_paths(node_null_inputs)
    if not null_paths:
        raise ValueError("No node null input files were provided")
    null_frames: list[pd.DataFrame] = []
    empty_null_paths: list[Path] = []
    for path in null_paths:
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            empty_null_paths.append(path)
            continue
        if frame.empty:
            empty_null_paths.append(path)
            continue
        null_frames.append(frame)
    if empty_null_paths:
        warnings.warn(
            "Ignoring empty node null input files: "
            + ", ".join(str(path) for path in empty_null_paths),
            RuntimeWarning,
            stacklevel=2,
        )
    if not null_frames:
        raise ValueError(
            "No node null rows were found in input files: "
            + ", ".join(str(path) for path in null_paths)
        )
    null_df = pd.concat(null_frames, ignore_index=True)
    if "phase" in null_df.columns:
        null_df = null_df[null_df["phase"] == "primary"].copy()

    p_values: list[float] = []
    null_counts: list[int] = []
    for _, row in summary_df.iterrows():
        og_id = row.get("orthogroup_id")
        t_obs = row.get("t_obs")
        pool = null_df.loc[null_df["orthogroup_id"] == og_id, "t_null"].to_numpy(
            dtype=float
        )
        p_values.append(max_stat_empirical_p(float(t_obs), pool))
        null_counts.append(int(np.sum(np.isfinite(pool))))
    summary_df["p_scan"] = p_values
    summary_df["q_scan_bh"] = bh_fdr(
        summary_df["p_scan"].to_numpy(dtype=float, na_value=np.nan)
    )
    summary_df["null_perms"] = null_counts
    summary_df["min_p_resolution"] = [
        float(1.0 / (1.0 + n)) if n > 0 else float("nan") for n in null_counts
    ]
    summary_df["node_null_task"] = "apply"

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": out_prefix.with_suffix(".node_scan_summary.csv"),
        "meta": out_prefix.with_suffix(".node_scan_apply_meta.json"),
    }
    summary_df.to_csv(outputs["summary"], index=False)
    outputs["meta"].write_text(
        json.dumps(
            {
                "node_null_task": "apply",
                "observed_summary": str(observed_summary),
                "node_null_inputs": [str(path) for path in null_paths],
                "null_scheme": "fixed_trait_clade_node_matrix_row_shuffle",
            },
            indent=2,
        )
    )
    return outputs
