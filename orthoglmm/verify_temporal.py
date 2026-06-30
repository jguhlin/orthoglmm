"""Temporal concordance helpers for candidate verification."""

from __future__ import annotations

import numpy as np
import dendropy


def _fitch_states(tree, state_map: dict):
    """Assign Fitch parsimony sets for a binary state map."""

    for node in tree.postorder_node_iter():
        if node.is_leaf():
            node.state_set = {int(state_map.get(node.taxon.label, 0))}
        else:
            child_sets = [c.state_set for c in node.child_node_iter()]
            inter = set.intersection(*child_sets)
            node.state_set = inter if inter else set.union(*child_sets)
    return tree


def _collect_gains(tree):
    gains = set()
    for node in tree.preorder_node_iter():
        if hasattr(node, "is_root") and callable(node.is_root):
            is_root = node.is_root()
        else:
            is_root = node.parent_node is None
        if is_root:
            continue
        curr = list(node.state_set)[0]
        parent = list(node.parent_node.state_set)[0]
        if parent == 0 and curr == 1:
            gains.add(
                node.taxon.label
                if node.is_leaf()
                else node.label or getattr(node, "taxon", None) or str(id(node))
            )
    return gains


def _node_ancestor_labels(node) -> set[str]:
    ancestors = set()
    while node.parent_node is not None:
        node = node.parent_node
        if node.taxon:
            ancestors.add(node.taxon.label)
        elif node.label:
            ancestors.add(node.label)
    return ancestors


def _node_descendant_labels(node) -> set[str]:
    return {leaf.taxon.label for leaf in node.leaf_iter() if leaf.taxon}


def _temporal_class_for_node(
    node, target_name: str, gene_gains: set
) -> tuple[float, str]:
    name_set = {node.taxon.label} if node.taxon else {target_name}
    if gene_gains & name_set:
        return 1.0, "Synchronous"
    if _node_ancestor_labels(node) & gene_gains:
        return 0.75, "Pre-adaptation"
    if _node_descendant_labels(node) & gene_gains:
        return 0.5, "Consolidation"
    return 0.0, "Clade-Linked"


def evaluate_temporal_concordance(
    tree_newick: str, trait_map: dict, gene_map: dict, target_branches: list[str]
):
    if not target_branches:
        return np.nan, "NA"
    tree = dendropy.Tree.get(
        path=str(tree_newick), schema="newick", preserve_underscores=True
    )
    _fitch_states(tree, trait_map)
    _collect_gains(tree)
    _fitch_states(tree, gene_map)
    gene_gains = _collect_gains(tree)

    best_score = 0.0
    best_class = "Clade-Linked"
    for target_name in target_branches:
        node = tree.find_node_with_label(
            target_name
        ) or tree.find_node_with_taxon_label(target_name)
        if node is None:
            continue
        score, classification = _temporal_class_for_node(node, target_name, gene_gains)
        if score > best_score:
            best_score, best_class = score, classification
    if best_score == 0.0 and best_class == "Clade-Linked":
        return np.nan, best_class
    return best_score, best_class
