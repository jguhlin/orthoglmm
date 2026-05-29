"""Predictor construction helpers for orthogroup trees."""

from __future__ import annotations

import re
import warnings
from collections import Counter

import jax.numpy as jnp

from orthoglmm.reconciliation import reconcile_and_count_events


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


def get_species_for_node(node):
    """Return normalized species names for leaves under a DendroPy node."""

    if not node:
        return []

    def clean_leaf_name(leaf_name):
        name_part = leaf_name.split("|")[0]
        name_parts = name_part.split("_")
        if len(name_parts) >= 2:
            return f"{name_parts[0]}_{name_parts[1]}"
        return name_part

    return [clean_leaf_name(_leaf_label(leaf)) for leaf in _iter_leaves_under(node)]


def generate_predictors_from_tree(gene_tree, species_list):
    """Generate presence/absence and copy-number vectors from a gene tree."""

    def _normalize_species_name(leaf_name: str) -> str:
        base = leaf_name.strip()
        if "|" in base:
            base = base.split("|")[0].strip()
            parts = [p for p in base.split("_") if p]
            if len(parts) >= 2:
                return f"{parts[0]}_{parts[1]}"
            return base
        return re.sub(r"_g\d+(?:\.t\d+)?$", "", base)

    species_in_tree = []
    n_mapped = 0
    for leaf in gene_tree.leaf_node_iter():
        norm = _normalize_species_name(_leaf_label(leaf))
        species_in_tree.append(norm)
        if norm in species_list:
            n_mapped += 1

    species_counts = Counter(species_in_tree)
    if species_in_tree and n_mapped == 0:
        warnings.warn(
            "Gene tree leaves did not match any entries in species_list after normalization; "
            "check naming conventions for gene tree tips and species_list.",
            UserWarning,
        )

    x_presence = jnp.array(
        [1 if sp in species_counts else 0 for sp in species_list], dtype=jnp.int32
    )
    x_copynumber = jnp.array(
        [species_counts.get(sp, 0) for sp in species_list], dtype=jnp.int32
    )
    return x_presence, x_copynumber


def generate_reconciliation_predictors(species_tree_file, gene_tree_file, species_list):
    """Generate duplication and loss count vectors from reconciliation."""

    events = reconcile_and_count_events(species_tree_file, gene_tree_file, quiet=True)
    if not events:
        return None, None
    x_duplications = jnp.array(
        [events.get(sp, {}).get("duplications", 0) for sp in species_list],
        dtype=jnp.int32,
    )
    x_losses = jnp.array(
        [events.get(sp, {}).get("losses", 0) for sp in species_list], dtype=jnp.int32
    )
    return x_duplications, x_losses
