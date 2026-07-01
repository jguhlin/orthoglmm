"""Input loading and candidate assembly for node scans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import glob
from typing import Sequence

import dendropy
import numpy as np

from orthoglmm.node_scan_types import GeneTreeScanData, NodeCandidate, NodeScanConfig
from orthoglmm.pipeline_io import load_prep_bundle
from orthoglmm.species_labels import match_species_from_label


@dataclass(frozen=True)
class GeneTreeCarrierData:
    og_id: str
    gene_tree: dendropy.Tree
    carrier_indices: np.ndarray
    carrier_species: list[str]
    y_subset: np.ndarray
    phylo_subset: np.ndarray
    covariates: np.ndarray | None
    weights: np.ndarray | None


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


def species_counts(
    gene_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for leaf in gene_tree.leaf_node_iter():
        sp = match_species_from_label(_leaf_label(leaf), species_list)
        if sp is not None:
            counts[sp] = counts.get(sp, 0) + 1
    return counts


def candidate_counts(y: np.ndarray, mask: np.ndarray) -> tuple[int, int, int, int]:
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
        p_in, p_out, q_in, q_out = candidate_counts(y_subset, mask)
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


def subset_covariates(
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


def load_gene_tree_carriers(tree_path: str | Path, prep: dict) -> GeneTreeCarrierData:
    tree_path = Path(tree_path)
    gene_tree = load_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    counts = species_counts(gene_tree, species_list)
    carrier_indices = np.array(
        [i for i, sp in enumerate(species_list) if counts.get(sp, 0) > 0], dtype=int
    )
    carrier_species = [species_list[i] for i in carrier_indices]
    y_subset = np.asarray(prep["phenotype"], dtype=float).reshape(-1)[carrier_indices]
    phylo_subset = np.asarray(prep["phylo_cov"], dtype=float)[
        np.ix_(carrier_indices, carrier_indices)
    ]
    covariates, weights = subset_covariates(prep, carrier_indices)
    return GeneTreeCarrierData(
        og_id=tree_path.name.replace("_tree.txt", "").replace(".tree", ""),
        gene_tree=gene_tree,
        carrier_indices=carrier_indices,
        carrier_species=carrier_species,
        y_subset=y_subset,
        phylo_subset=phylo_subset,
        covariates=covariates,
        weights=weights,
    )


def load_gene_tree_scan_data(
    tree_path: str | Path, prep: dict, config: NodeScanConfig
) -> GeneTreeScanData:
    carriers = load_gene_tree_carriers(tree_path, prep)
    return GeneTreeScanData(
        og_id=carriers.og_id,
        carrier_indices=carriers.carrier_indices,
        carrier_species=carriers.carrier_species,
        y_subset=carriers.y_subset,
        phylo_subset=carriers.phylo_subset,
        covariates=carriers.covariates,
        weights=carriers.weights,
        eligible_candidates=build_node_candidates(
            carriers.gene_tree, carriers.carrier_species, carriers.y_subset, config
        ),
    )
