"""Deterministic internal-node clade enrichment scans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import glob
import hashlib
from typing import Sequence

import dendropy
import numpy as np
import pandas as pd

from orthoglmm.pipeline_io import load_prep_bundle
from orthoglmm.species_labels import match_species_from_label, normalize_species_label
from orthoglmm.statistics import max_stat_empirical_p
from orthoglmm.node_scan_screen import (
    _next_power_of_two,
    _raw_abs_score,
    _raw_prefilter_candidates,
    jax_ridge_screen_nodes,
    prune_redundant_candidates,
    select_candidate_subset,
    select_candidates_with_screen,
)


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


_CLADE_BLOCK_CACHE: dict[
    tuple[str, int | None, int, tuple[str, ...]], list[list[int]]
] = {}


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
    from orthoglmm.node_scan_runner import run_node_scan as _run_node_scan

    return _run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def _shard_perm_indices(total: int, shard_index: int, n_shards: int) -> np.ndarray:
    from orthoglmm.node_scan_runner import _shard_perm_indices as _impl

    return _impl(total, shard_index, n_shards)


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
    from orthoglmm.node_scan_runner import run_node_scan_fit_shard as _impl

    return _impl(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        shard_index=shard_index,
        n_shards=n_shards,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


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
    from orthoglmm.node_scan_runner import run_node_scan_null_shard as _impl

    return _impl(
        prep_npz=prep_npz,
        species_tree=species_tree,
        out_prefix=out_prefix,
        shard_index=shard_index,
        n_shards=n_shards,
        gene_tree_glob=gene_tree_glob,
        gene_tree_list=gene_tree_list,
        config=config,
        workers=workers,
        worker_threads=worker_threads,
    )


def _expand_input_paths(patterns: Sequence[str | Path]) -> list[Path]:
    from orthoglmm.node_scan_runner import _expand_input_paths as _impl

    return _impl(patterns)


def run_node_scan_apply_shards(
    *,
    observed_summary: str | Path,
    node_null_inputs: Sequence[str | Path],
    out_prefix: str | Path,
) -> dict[str, Path]:
    from orthoglmm.node_scan_runner import run_node_scan_apply_shards as _impl

    return _impl(
        observed_summary=observed_summary,
        node_null_inputs=node_null_inputs,
        out_prefix=out_prefix,
    )
