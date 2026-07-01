"""Stem-branch sequence triage scan helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import dendropy
import numpy as np

from orthoglmm.species_labels import leaf_label as _leaf_label
from orthoglmm.statistics import max_stat_empirical_p


@dataclass(frozen=True)
class _StemScanConfig:
    min_clade_size: int
    min_out_size: int
    min_positive_count: int
    min_positive_fraction: float
    null_perms: int
    seed: int


@dataclass(frozen=True)
class _StemCandidateContext:
    species_tree: dendropy.Tree
    carrier_species: list[str]
    selected_label_to_species: dict[str, str]
    taxon_by_species: dict[str, object]
    species_to_idx: dict[str, int]
    phenotype_by_species: dict[str, float]
    rer_epsilon: float
    config: _StemScanConfig


@dataclass(frozen=True)
class _StemCandidateResult:
    row: dict
    mask: np.ndarray
    ratio: float


def _sequence_core():
    from orthoglmm import sequence_triage_core

    return sequence_triage_core


def _stem_scan_config(
    *,
    min_clade_size: int,
    min_out_size: int,
    min_positive_count: int,
    min_positive_fraction: float,
    null_perms: int,
    seed: int,
) -> _StemScanConfig:
    return _StemScanConfig(
        min_clade_size=int(min_clade_size),
        min_out_size=int(min_out_size),
        min_positive_count=int(min_positive_count),
        min_positive_fraction=float(min_positive_fraction),
        null_perms=int(null_perms),
        seed=int(seed),
    )


def _stable_seed(label: str, seed: int) -> int:
    label_seed = int.from_bytes(
        hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little"
    )
    return int(seed) ^ label_seed


def _empty_stem_summary() -> dict[str, float | int | str]:
    return {
        "stem_best_ratio": float("nan"),
        "stem_best_gene_edge": float("nan"),
        "stem_best_species_edge": float("nan"),
        "stem_best_n_in": 0,
        "stem_best_p_in": 0,
        "stem_best_positive_fraction": float("nan"),
        "stem_best_species": "",
        "stem_scan_p": float("nan"),
        "stem_scan_fdr": float("nan"),
        "stem_scan_p_method": "not_run",
        "stem_null_perms": 0,
        "stem_n_candidates": 0,
        "stem_n_enriched": 0,
    }


def _stem_candidate_rows(
    *,
    gene_tree: dendropy.Tree,
    species_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    relaxed_max_copy: int,
    rer_epsilon: float,
    config: _StemScanConfig,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    core = _sequence_core()
    leaf_map = core._representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if leaf_map is None:
        return [], np.zeros((0,), dtype=float), np.zeros((0, 0), dtype=bool)

    context = _stem_candidate_context(
        species_tree=species_tree,
        species_list=species_list,
        phenotype=phenotype,
        leaf_map=leaf_map,
        rer_epsilon=rer_epsilon,
        config=config,
    )
    rows: list[dict] = []
    masks: list[np.ndarray] = []
    ratios: list[float] = []
    node_id = 0
    for node in gene_tree.postorder_node_iter():
        if node.is_leaf():
            continue
        node_id += 1
        candidate = _stem_candidate_for_node(node, node_id, context)
        if candidate is None:
            continue
        rows.append(candidate.row)
        masks.append(candidate.mask)
        ratios.append(candidate.ratio)

    if not rows:
        return (
            [],
            np.zeros((0,), dtype=float),
            np.zeros((len(context.carrier_species), 0), dtype=bool),
        )
    return rows, np.array(ratios, dtype=float), np.column_stack(masks)


def _stem_candidate_context(
    *,
    species_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    leaf_map: dict[str, object],
    rer_epsilon: float,
    config: _StemScanConfig,
) -> _StemCandidateContext:
    core = _sequence_core()
    carrier_species = [sp for sp in species_list if sp in leaf_map]
    return _StemCandidateContext(
        species_tree=species_tree,
        carrier_species=carrier_species,
        selected_label_to_species={
            _leaf_label(leaf): sp for sp, leaf in leaf_map.items()
        },
        taxon_by_species=core._species_taxon_map(species_tree, carrier_species),
        species_to_idx={sp: i for i, sp in enumerate(carrier_species)},
        phenotype_by_species={
            sp: float(phenotype[species_list.index(sp)]) for sp in carrier_species
        },
        rer_epsilon=rer_epsilon,
        config=config,
    )


def _stem_candidate_for_node(
    node: object, node_id: int, context: _StemCandidateContext
) -> _StemCandidateResult | None:
    core = _sequence_core()
    desc = _selected_descendant_species(node, context.selected_label_to_species)
    n_out = len(context.carrier_species) - len(desc)
    if not _stem_candidate_size_passes(desc, n_out, context.config):
        return None
    gene_edge_float = core._finite_edge_length(node)
    species_edge = core._species_mrca_stem_length(
        context.species_tree, context.taxon_by_species, desc
    )
    if not _valid_stem_edges(gene_edge_float, species_edge):
        return None
    p_in, p_out, positive_fraction, out_fraction = _stem_trait_fractions(
        desc, context.carrier_species, context.phenotype_by_species
    )
    ratio = float(gene_edge_float / (species_edge + float(context.rer_epsilon)))
    row = _stem_candidate_record(
        node_id=node_id,
        desc=desc,
        n_out=n_out,
        p_in=p_in,
        p_out=p_out,
        positive_fraction=positive_fraction,
        out_fraction=out_fraction,
        config=context.config,
        gene_edge_float=gene_edge_float,
        species_edge=species_edge,
        ratio=ratio,
    )
    mask = _species_mask(desc, len(context.carrier_species), context.species_to_idx)
    return _StemCandidateResult(row=row, mask=mask, ratio=ratio)


def _stem_candidate_size_passes(
    desc: Sequence[str], n_out: int, config: _StemScanConfig
) -> bool:
    return len(desc) >= int(config.min_clade_size) and n_out >= int(config.min_out_size)


def _valid_stem_edges(gene_edge: float, species_edge: float) -> bool:
    return (
        np.isfinite(gene_edge)
        and np.isfinite(species_edge)
        and gene_edge >= 0.0
        and species_edge >= 0.0
    )


def _selected_descendant_species(
    node: object, selected_label_to_species: dict[str, str]
) -> list[str]:
    return sorted(
        {
            selected_label_to_species[label]
            for leaf in node.leaf_iter()
            if (label := _leaf_label(leaf)) in selected_label_to_species
        }
    )


def _species_mask(
    species: Sequence[str], n_species: int, species_to_idx: dict[str, int]
) -> np.ndarray:
    mask = np.zeros(n_species, dtype=bool)
    for sp in species:
        mask[species_to_idx[sp]] = True
    return mask


def _stem_trait_fractions(
    desc: Sequence[str],
    carrier_species: Sequence[str],
    phenotype_by_species: dict[str, float],
) -> tuple[int, int, float, float]:
    desc_set = set(desc)
    y_in = np.array([phenotype_by_species[sp] for sp in desc], dtype=float)
    y_out = np.array(
        [phenotype_by_species[sp] for sp in carrier_species if sp not in desc_set],
        dtype=float,
    )
    p_in = int(np.sum(y_in == 1.0))
    p_out = int(np.sum(y_out == 1.0))
    n_in = len(desc)
    n_out = len(carrier_species) - n_in
    positive_fraction = float(p_in / n_in) if n_in else float("nan")
    out_fraction = float(p_out / n_out) if n_out else float("nan")
    return p_in, p_out, positive_fraction, out_fraction


def _stem_candidate_record(
    *,
    node_id: int,
    desc: Sequence[str],
    n_out: int,
    p_in: int,
    p_out: int,
    positive_fraction: float,
    out_fraction: float,
    config: _StemScanConfig,
    gene_edge_float: float,
    species_edge: float,
    ratio: float,
) -> dict:
    enriched = bool(
        p_in >= int(config.min_positive_count)
        and np.isfinite(positive_fraction)
        and positive_fraction >= float(config.min_positive_fraction)
        and positive_fraction > out_fraction
    )
    return {
        "stem_node_id": node_id,
        "stem_n_in": len(desc),
        "stem_n_out": n_out,
        "stem_p_in": p_in,
        "stem_p_out": p_out,
        "stem_positive_fraction": positive_fraction,
        "stem_out_positive_fraction": out_fraction,
        "stem_enriched": enriched,
        "stem_gene_edge": gene_edge_float,
        "stem_species_edge": species_edge,
        "stem_ratio": ratio,
        "stem_species": ";".join(desc),
    }


def _stem_scan_summary(
    *,
    og_id: str,
    gene_tree: dendropy.Tree,
    species_tree: dendropy.Tree | None,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_pass: bool,
    relaxed_max_copy: int,
    rer_epsilon: float,
    config: _StemScanConfig,
    diagnostics: list[str],
) -> tuple[dict, list[dict]]:
    summary = _empty_stem_summary()
    summary["stem_null_perms"] = int(config.null_perms)
    if not orthology_pass:
        diagnostics.append("stem_rer_skipped_orthology_filter_failed")
        return summary, []
    if not length_sd_pass:
        diagnostics.append("stem_rer_skipped_alignment_filter_failed")
        return summary, []
    if species_tree is None:
        diagnostics.append("stem_rer_skipped_missing_species_tree")
        return summary, []

    rows, ratios, masks = _stem_candidate_rows(
        gene_tree=gene_tree,
        species_tree=species_tree,
        species_list=species_list,
        phenotype=phenotype,
        sequence_lengths=sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        config=config,
    )
    summary["stem_n_candidates"] = len(rows)
    if not rows:
        diagnostics.append("stem_rer_skipped_no_candidate_clades")
        return summary, []

    enriched_idx = [i for i, row in enumerate(rows) if bool(row["stem_enriched"])]
    summary["stem_n_enriched"] = len(enriched_idx)
    if not enriched_idx:
        diagnostics.append("stem_rer_skipped_no_enriched_clades")
        return summary, rows

    best_idx = max(enriched_idx, key=lambda i: float(rows[i]["stem_ratio"]))
    best = rows[best_idx]
    _set_best_stem_summary(summary, best)
    if int(config.null_perms) <= 0:
        summary["stem_scan_p_method"] = "not_run"
        return summary, rows

    carrier_species_count = int(masks.shape[0])
    y = _stem_carrier_phenotype(
        gene_tree,
        species_list,
        phenotype,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if y is None or y.shape[0] != carrier_species_count:
        diagnostics.append("stem_rer_skipped_null_shape_mismatch")
        return summary, rows

    rng = np.random.default_rng(_stable_seed(og_id, int(config.seed)))
    null_stats = _stem_label_shuffle_null_stats(
        y=y,
        masks=masks,
        ratios=ratios,
        config=config,
        rng=rng,
    )
    summary["stem_scan_p"] = max_stat_empirical_p(
        float(summary["stem_best_ratio"]), null_stats
    )
    summary["stem_scan_p_method"] = "label_shuffle"
    return summary, rows


def _set_best_stem_summary(summary: dict, best: dict) -> None:
    summary.update(
        {
            "stem_best_ratio": float(best["stem_ratio"]),
            "stem_best_gene_edge": float(best["stem_gene_edge"]),
            "stem_best_species_edge": float(best["stem_species_edge"]),
            "stem_best_n_in": int(best["stem_n_in"]),
            "stem_best_p_in": int(best["stem_p_in"]),
            "stem_best_positive_fraction": float(best["stem_positive_fraction"]),
            "stem_best_species": str(best["stem_species"]),
        }
    )


def _stem_carrier_phenotype(
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    *,
    relaxed_max_copy: int,
) -> np.ndarray | None:
    leaf_map = _sequence_core()._representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if leaf_map is None:
        return None
    carrier_species = [sp for sp in species_list if sp in leaf_map]
    return np.asarray(
        [float(phenotype[species_list.index(sp)]) for sp in carrier_species],
        dtype=float,
    )


def _stem_label_shuffle_null_stats(
    *,
    y: np.ndarray,
    masks: np.ndarray,
    ratios: np.ndarray,
    config: _StemScanConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    null_stats = np.zeros(int(config.null_perms), dtype=float)
    masks_float = masks.astype(float)
    n_in_vec = masks_float.sum(axis=0)
    n_out_vec = float(masks.shape[0]) - n_in_vec
    for idx in range(int(config.null_perms)):
        null_stats[idx] = _stem_label_shuffle_stat(
            y_perm=rng.permutation(y),
            masks_float=masks_float,
            ratios=ratios,
            n_in_vec=n_in_vec,
            n_out_vec=n_out_vec,
            config=config,
        )
    return null_stats


def _stem_label_shuffle_stat(
    *,
    y_perm: np.ndarray,
    masks_float: np.ndarray,
    ratios: np.ndarray,
    n_in_vec: np.ndarray,
    n_out_vec: np.ndarray,
    config: _StemScanConfig,
) -> float:
    p_in_vec = y_perm @ masks_float
    p_out_vec = float(np.sum(y_perm == 1.0)) - p_in_vec
    frac_vec = np.divide(
        p_in_vec,
        n_in_vec,
        out=np.full_like(p_in_vec, np.nan),
        where=n_in_vec > 0.0,
    )
    out_frac_vec = np.divide(
        p_out_vec,
        n_out_vec,
        out=np.full_like(p_out_vec, np.nan),
        where=n_out_vec > 0.0,
    )
    qualified = (
        (p_in_vec >= int(config.min_positive_count))
        & np.isfinite(frac_vec)
        & (frac_vec >= float(config.min_positive_fraction))
        & (frac_vec > out_frac_vec)
        & np.isfinite(ratios)
    )
    return float(np.max(ratios[qualified])) if bool(np.any(qualified)) else 0.0
