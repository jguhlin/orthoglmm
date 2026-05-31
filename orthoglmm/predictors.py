"""Predictor construction helpers for orthogroup trees."""

from __future__ import annotations

import warnings
from collections import Counter

import jax.numpy as jnp

from orthoglmm.reconciliation import reconcile_and_count_events
from orthoglmm.species_labels import match_species_from_label, normalize_species_label


def _leaf_label(leaf) -> str:
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def _iter_leaves_under(node):
    if node.is_leaf():
        yield node
    else:
        for child in node.child_node_iter():
            yield from _iter_leaves_under(child)


def normalize_species_name(leaf_name: str) -> str:
    """Normalize common OrthoFinder/gene-tree leaf labels to species names."""

    return normalize_species_label(str(leaf_name))


def species_counts_from_tree(
    gene_tree, species_list: list[str] | None = None
) -> Counter:
    """Count normalized species labels across all leaves in a gene tree."""

    if species_list is not None:
        return Counter(
            sp
            for leaf in gene_tree.leaf_node_iter()
            if (sp := match_species_from_label(_leaf_label(leaf), species_list))
            is not None
        )
    return Counter(
        normalize_species_name(_leaf_label(leaf)) for leaf in gene_tree.leaf_node_iter()
    )


def predictors_from_species_counts(species_counts: Counter, species_list: list[str]):
    """Build presence/copy-number predictors from normalized species counts."""

    x_presence = jnp.array(
        [1 if sp in species_counts else 0 for sp in species_list], dtype=jnp.int32
    )
    x_copynumber = jnp.array(
        [species_counts.get(sp, 0) for sp in species_list], dtype=jnp.int32
    )
    return x_presence, x_copynumber


def get_species_for_node(node):
    """Return normalized species names for leaves under a DendroPy node."""

    if not node:
        return []
    return [
        normalize_species_name(_leaf_label(leaf)) for leaf in _iter_leaves_under(node)
    ]


def generate_predictors_from_tree(gene_tree, species_list):
    """Generate presence/absence and copy-number vectors from a gene tree."""

    species_counts = species_counts_from_tree(gene_tree, species_list)
    species_in_tree = list(species_counts.elements())
    n_mapped = sum(count for sp, count in species_counts.items() if sp in species_list)
    species_counts = Counter(species_in_tree)
    if species_in_tree and n_mapped == 0:
        warnings.warn(
            "Gene tree leaves did not match any entries in species_list after normalization; "
            "check naming conventions for gene tree tips and species_list.",
            UserWarning,
        )

    return predictors_from_species_counts(species_counts, species_list)


def reconciliation_events_to_predictors(events: dict, species_list: list[str]):
    """Convert reconciliation event dicts to duplication/loss vectors."""

    x_duplications = jnp.array(
        [events.get(sp, {}).get("duplications", 0) for sp in species_list],
        dtype=jnp.int32,
    )
    x_losses = jnp.array(
        [events.get(sp, {}).get("losses", 0) for sp in species_list], dtype=jnp.int32
    )
    return x_duplications, x_losses


def generate_reconciliation_predictors(species_tree_file, gene_tree_file, species_list):
    """Generate duplication and loss count vectors from reconciliation."""

    events = reconcile_and_count_events(species_tree_file, gene_tree_file, quiet=True)
    if not events:
        return None, None
    return reconciliation_events_to_predictors(events, species_list)
