from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import jax.numpy as jnp
import dendropy


def _normalize_species_label(label: str) -> str:
    """Normalize a tree tip label to match Genus_species in species lists.

    Strategy:
    - If a '|' is present, drop everything after it, then keep the first two '_' tokens.
    - Otherwise, keep the label as-is.
    """
    s = (label or "").strip()
    if "|" in s:
        s = s.split("|")[0].strip()
        parts = [p for p in s.split("_") if p]
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return s
    return s


def _leaf_label(leaf) -> str:
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def _count_leaves(node) -> int:
    # Fast leaf count without constructing lists
    cnt = 0
    for leaf in node.leaf_iter():
        cnt += 1
    return cnt


def derive_clade_blocks(
    species_tree_file: str,
    species_list: Sequence[str],
    target_blocks: int = 16,
) -> List[List[int]]:
    """Partition the species tree into ~target_blocks monophyletic blocks.

    Greedy top-down splitting: iteratively split the current largest block
    into its child subtrees until reaching target_blocks or no further splits.

    Returns a list of index lists (indices into species_list) for each block.
    """
    if target_blocks <= 1:
        return [list(range(len(species_list)))]

    tree = dendropy.Tree.get(path=species_tree_file, schema="newick", preserve_underscores=True)
    # Ensure bipartitions are computed for consistent child relationships
    tree.encode_bipartitions()

    # Start with the root node as a single block
    blocks = [tree.seed_node]

    def _children(n):
        return [c for c in n.child_node_iter()]

    # Split until we reach the desired number of blocks or cannot split further
    while len(blocks) < target_blocks:
        # Pick the largest block that can be split (has >= 2 children and >=2 leaves)
        candidates = [(i, _count_leaves(b)) for i, b in enumerate(blocks)]
        # Sort by leaf count descending
        candidates.sort(key=lambda t: t[1], reverse=True)
        chosen_idx = None
        for i, _nleaves in candidates:
            kids = _children(blocks[i])
            if len(kids) >= 2 and _count_leaves(blocks[i]) >= 2:
                chosen_idx = i
                break
        if chosen_idx is None:
            break
        node = blocks.pop(chosen_idx)
        kids = _children(node)
        # Replace with its immediate children as new blocks
        blocks.extend(kids)
        if len(blocks) >= target_blocks:
            break

    # Map each block to indices in species_list
    name_to_idx = {s: i for i, s in enumerate(species_list)}
    blocks_idx: List[List[int]] = []
    for b in blocks:
        idxs: List[int] = []
        for leaf in b.leaf_node_iter():
            nm = _normalize_species_label(_leaf_label(leaf))
            if nm in name_to_idx:
                idxs.append(int(name_to_idx[nm]))
        # De-duplicate and sort for stable behavior
        idxs = sorted(set(idxs))
        if idxs:
            blocks_idx.append(idxs)

    # Ensure coverage: any species not included (e.g., missing from tree labels)
    # will be added as singleton blocks to preserve indices.
    covered = set(j for blk in blocks_idx for j in blk)
    for j in range(len(species_list)):
        if j not in covered:
            blocks_idx.append([j])

    return blocks_idx


def permute_within_blocks(y: np.ndarray | jnp.ndarray, blocks: Sequence[Sequence[int]], rng: np.random.Generator) -> np.ndarray:
    """Return a copy of y with values permuted independently within each block.

    Works for 1-D arrays; returns a NumPy array to avoid JAX device copies in callers.
    """
    y_np = np.asarray(y).copy()
    for blk in blocks:
        if len(blk) <= 1:
            continue
        idx = np.array(blk, dtype=int)
        perm = rng.permutation(len(idx))
        y_np[idx] = y_np[idx[perm]]
    return y_np

