from __future__ import annotations

from typing import List, Sequence

import dendropy
import jax.numpy as jnp
import numpy as np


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


def _child_nodes(node) -> list:
    return [child for child in node.child_node_iter()]


def _split_largest_block(blocks: list) -> bool:
    candidates = [(i, _count_leaves(block)) for i, block in enumerate(blocks)]
    candidates.sort(key=lambda item: item[1], reverse=True)
    for idx, n_leaves in candidates:
        children = _child_nodes(blocks[idx])
        if len(children) >= 2 and n_leaves >= 2:
            node = blocks.pop(idx)
            blocks.extend(_child_nodes(node))
            return True
    return False


def _tree_blocks_to_species_indices(
    blocks: Sequence, species_list: Sequence[str]
) -> list[list[int]]:
    name_to_idx = {species: i for i, species in enumerate(species_list)}
    blocks_idx: list[list[int]] = []
    for block in blocks:
        idxs: list[int] = []
        for leaf in block.leaf_iter():
            name = _normalize_species_label(_leaf_label(leaf))
            if name in name_to_idx:
                idxs.append(int(name_to_idx[name]))
        idxs = sorted(set(idxs))
        if idxs:
            blocks_idx.append(idxs)
    return blocks_idx


def _append_uncovered_singletons(
    blocks_idx: list[list[int]], n_species: int
) -> list[list[int]]:
    covered = set(idx for block in blocks_idx for idx in block)
    for idx in range(n_species):
        if idx not in covered:
            blocks_idx.append([idx])
    return blocks_idx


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

    tree = dendropy.Tree.get(
        path=species_tree_file, schema="newick", preserve_underscores=True
    )
    # Ensure bipartitions are computed for consistent child relationships
    tree.encode_bipartitions()

    blocks = [tree.seed_node]
    while len(blocks) < target_blocks:
        if not _split_largest_block(blocks):
            break
        if len(blocks) >= target_blocks:
            break

    blocks_idx = _tree_blocks_to_species_indices(blocks, species_list)
    return _append_uncovered_singletons(blocks_idx, len(species_list))


def _permute_block_in_place(
    y: np.ndarray, block: Sequence[int], rng: np.random.Generator
) -> None:
    if len(block) <= 1:
        return
    idx = np.array(block, dtype=int)
    perm = rng.permutation(len(idx))
    y[idx] = y[idx[perm]]


def permute_within_blocks(
    y: np.ndarray | jnp.ndarray,
    blocks: Sequence[Sequence[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a copy of y with values permuted independently within each block.

    Works for 1-D arrays; returns a NumPy array to avoid JAX device copies in callers.
    """
    y_np = np.asarray(y).copy()
    for blk in blocks:
        _permute_block_in_place(y_np, blk, rng)
    return y_np
