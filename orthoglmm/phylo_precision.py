"""Sparse tree precision utilities for Brownian phylogenetic effects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import dendropy
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class TreePrecision:
    """Sparse Brownian precision over non-root tree nodes.

    The root state is fixed to zero. Each non-root node state contributes a
    Brownian increment penalty ``(x_child - x_parent)^2 / branch_length``. With
    internal nodes retained, the precision matrix is sparse and tree-structured;
    its dense inverse tip block matches the usual Brownian tip covariance on
    small trees.
    """

    precision: sparse.csr_matrix
    node_labels: list[str]
    tip_labels: list[str]
    tip_indices: np.ndarray
    branch_lengths: np.ndarray


def _load_tree(tree: str | Path) -> dendropy.Tree:
    path = Path(str(tree))
    if path.exists():
        return dendropy.Tree.get(
            path=str(path),
            schema="newick",
            preserve_underscores=True,
            rooting="force-rooted",
        )
    return dendropy.Tree.get(
        data=str(tree),
        schema="newick",
        preserve_underscores=True,
        rooting="force-rooted",
    )


def _node_label(node: dendropy.Node, fallback_index: int) -> str:
    if getattr(node, "taxon", None) is not None and node.taxon.label is not None:
        return str(node.taxon.label)
    if getattr(node, "label", None):
        return str(node.label)
    return f"internal_{fallback_index}"


def brownian_tree_precision(
    tree: str | Path,
    *,
    species_order: Sequence[str] | None = None,
    min_branch_length: float = 1e-8,
) -> TreePrecision:
    """Build a sparse Brownian precision matrix over all non-root tree nodes."""

    dendro_tree = _load_tree(tree)
    seed = dendro_tree.seed_node
    if seed is None:
        raise ValueError("Tree has no root/seed node")

    node_to_idx: dict[int, int] = {}
    node_labels: list[str] = []
    tip_labels: list[str] = []
    branch_lengths: list[float] = []

    for node in dendro_tree.preorder_node_iter():
        if node is seed:
            continue
        idx = len(node_labels)
        node_to_idx[id(node)] = idx
        label = _node_label(node, idx)
        node_labels.append(label)
        if node.is_leaf():
            tip_labels.append(label)

    if not node_labels:
        raise ValueError("Tree has no non-root nodes")

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    def add(i: int, j: int, value: float) -> None:
        rows.append(i)
        cols.append(j)
        data.append(float(value))

    for node in dendro_tree.preorder_node_iter():
        if node is seed:
            continue
        child_idx = node_to_idx[id(node)]
        parent = node.parent_node
        length = node.edge.length if node.edge is not None else None
        length = max(
            float(length if length is not None else min_branch_length),
            min_branch_length,
        )
        branch_lengths.append(length)
        weight = 1.0 / length
        add(child_idx, child_idx, weight)
        if parent is not None and parent is not seed:
            parent_idx = node_to_idx[id(parent)]
            add(parent_idx, parent_idx, weight)
            add(parent_idx, child_idx, -weight)
            add(child_idx, parent_idx, -weight)

    precision = sparse.coo_matrix(
        (data, (rows, cols)),
        shape=(len(node_labels), len(node_labels)),
        dtype=np.float64,
    ).tocsr()

    label_to_idx = {label: i for i, label in enumerate(node_labels)}
    if species_order is None:
        ordered_tips = tip_labels
    else:
        ordered_tips = [str(label) for label in species_order]
        missing = [label for label in ordered_tips if label not in label_to_idx]
        if missing:
            raise ValueError(
                f"{len(missing)} species are missing from tree precision: {missing[:5]}"
            )
    tip_indices = np.asarray([label_to_idx[label] for label in ordered_tips], dtype=int)

    return TreePrecision(
        precision=precision,
        node_labels=node_labels,
        tip_labels=ordered_tips,
        tip_indices=tip_indices,
        branch_lengths=np.asarray(branch_lengths, dtype=np.float64),
    )


def dense_tip_covariance_from_precision(tree_precision: TreePrecision) -> np.ndarray:
    """Return the dense tip covariance implied by a small sparse precision."""

    cov = np.linalg.inv(tree_precision.precision.toarray())
    idx = np.asarray(tree_precision.tip_indices, dtype=int)
    return cov[np.ix_(idx, idx)]
