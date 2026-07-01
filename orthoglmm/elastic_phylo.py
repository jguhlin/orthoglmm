"""Elastic phylogenetic kernel with learnable branch scalars.

This module provides tools for fitting phylogenetic GLMMs where branch lengths
can be stretched or shrunk based on trait data. This allows the phylogeny to
adapt to heterogeneous evolutionary rates across lineages.

The key innovation is treating branch scalars as learnable parameters that are
optimized jointly with the GLMM parameters, with an L2 penalty to prevent
overfitting and keep the tree close to its original form.
"""

from __future__ import annotations

from typing import Tuple, Dict, Optional

import numpy as np
import dendropy

import jax
import jax.numpy as jnp

# Ensure float64 for numerical stability with ill-conditioned matrices
jax.config.update("jax_enable_x64", True)


# -----------------------------------------------------------------------------
# Tree parsing and edge representation
# -----------------------------------------------------------------------------


def tree_to_edge_list(
    tree_newick: str,
    preserve_underscores: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Convert a phylogenetic tree to sparse edge representation.

    This function parses a Newick tree and extracts the edges and their
    branch lengths in a format suitable for JAX-based computation.

    Parameters
    ----------
    tree_newick : str
        Path to tree file in Newick format.
    preserve_underscores : bool, default=True
        Whether to preserve underscores in taxon labels.

    Returns
    -------
    rows : np.ndarray
        Source node indices for each edge, shape (n_edges,).
    cols : np.ndarray
        Target node indices for each edge, shape (n_edges,).
    base_lengths : np.ndarray
        Branch lengths for each edge, shape (n_edges,).
    node_to_idx : dict
        Mapping from node labels to integer indices.

    Notes
    -----
    The tree is traversed in postorder to assign consistent indices to all
    nodes (both internal and leaves). Edges are encoded in both directions
    (parent→child and child→parent) to ensure symmetry in the resulting
    covariance matrix.
    """
    tree = _load_tree(tree_newick, preserve_underscores=preserve_underscores)
    node_to_idx, node_obj_to_idx = _index_tree_nodes(tree)
    if not node_to_idx:
        raise ValueError("Tree has no nodes with labels")

    edge_records = _bidirectional_edge_records(tree, node_obj_to_idx)
    if not edge_records:
        raise ValueError("No edges extracted from tree")
    rows, cols, base_lengths = _edge_record_arrays(edge_records)
    return rows, cols, base_lengths, node_to_idx


def _load_tree(tree_newick: str, *, preserve_underscores: bool) -> dendropy.Tree:
    try:
        return dendropy.Tree.get(
            path=tree_newick,
            schema="newick",
            preserve_underscores=preserve_underscores,
            rooting="force-rooted",
        )
    except Exception as exc:
        raise ValueError(f"Failed to parse tree from {tree_newick}: {exc}") from exc


def _index_tree_nodes(tree: dendropy.Tree) -> tuple[dict[str, int], dict[int, int]]:
    node_to_idx: dict[str, int] = {}
    node_obj_to_idx: dict[int, int] = {}
    for idx, node in enumerate(tree.postorder_node_iter()):
        label = _get_node_label(node) or f"internal_{idx}"
        node_to_idx[label] = idx
        node_obj_to_idx[id(node)] = idx
    return node_to_idx, node_obj_to_idx


def _bidirectional_edge_records(
    tree: dendropy.Tree, node_obj_to_idx: dict[int, int]
) -> list[tuple[int, int, float]]:
    records: list[tuple[int, int, float]] = []
    for edge in tree.postorder_edge_iter():
        record = _edge_record(edge, node_obj_to_idx)
        if record is not None:
            records.extend(_bidirectional_record(record))
    return records


def _edge_record(
    edge: dendropy.Edge, node_obj_to_idx: dict[int, int]
) -> tuple[int, int, float] | None:
    parent = edge.tail_node
    child = edge.head_node
    if parent is None or child is None or parent is child:
        return None
    parent_idx = node_obj_to_idx.get(id(parent))
    child_idx = node_obj_to_idx.get(id(child))
    if parent_idx is None or child_idx is None:
        return None
    length = edge.length if edge.length is not None else 0.0
    return parent_idx, child_idx, float(length)


def _bidirectional_record(
    record: tuple[int, int, float],
) -> list[tuple[int, int, float]]:
    parent_idx, child_idx, length = record
    return [(parent_idx, child_idx, length), (child_idx, parent_idx, length)]


def _edge_record_arrays(
    records: list[tuple[int, int, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols, lengths = zip(*records)
    return (
        np.array(rows, dtype=np.int32),
        np.array(cols, dtype=np.int32),
        np.array(lengths, dtype=np.float64),
    )


def _get_node_label(node) -> Optional[str]:
    """Extract label from a dendropy Node, handling taxon vs label."""
    if hasattr(node, "taxon") and node.taxon is not None:
        return node.taxon.label
    if hasattr(node, "label") and node.label is not None:
        return node.label
    return None


# -----------------------------------------------------------------------------
# Elastic covariance computation
# -----------------------------------------------------------------------------


def elastic_covariance_from_edges(
    rows: np.ndarray,
    cols: np.ndarray,
    base_lengths: np.ndarray,
    log_branch_scalars: jax.Array,
    jitter: float = 1e-6,
) -> jax.Array:
    """Compute phylogenetic covariance with elastic branch lengths.

    For each branch i, the effective length is:
        l_i = base_lengths[i] * exp(log_branch_scalars[i])

    This is then converted to a weight (inverse length), and the covariance
    is computed as the pseudoinverse of the weighted graph Laplacian.

    Parameters
    ----------
    rows : np.ndarray
        Source node indices, shape (n_edges,).
    cols : np.ndarray
        Target node indices, shape (n_edges,).
    base_lengths : np.ndarray
        Original branch lengths, shape (n_edges,).
    log_branch_scalars : jax.Array
        Learnable log-scalars for each edge, shape (n_edges,).
    jitter : float, default=1e-6
        Small value added to diagonal for numerical stability.

    Returns
    -------
    jax.Array
        Phylogenetic covariance matrix, shape (n_nodes, n_nodes).

    Notes
    -----
    The covariance is computed as the pseudoinverse of the graph Laplacian
    constructed from the stretched branch lengths. This is equivalent to the
    Brownian motion model of evolution on a tree.
    """
    rows_np = np.asarray(rows, dtype=np.int32)
    cols_np = np.asarray(cols, dtype=np.int32)

    rows_j = jnp.asarray(rows, dtype=jnp.int32)
    cols_j = jnp.asarray(cols, dtype=jnp.int32)
    base_lengths_j = jnp.asarray(base_lengths, dtype=jnp.float64)
    log_scalars = jnp.asarray(log_branch_scalars, dtype=jnp.float64)

    # Number of nodes is static metadata from the tree, not a traced value.
    n_nodes = int(max(np.max(rows_np), np.max(cols_np))) + 1
    _validate_bidirectional_edge_shapes(rows_j, cols_j, base_lengths_j)

    # tree_to_edge_list emits [parent->child, child->parent] for each branch.
    # Collapse each pair so the branch scaling stays symmetric even if the caller
    # perturbs only one side of a directed pair.
    parent_idx = rows_np[0::2]
    child_idx = cols_np[0::2]
    stretched_lengths = _stretched_pair_lengths(base_lengths_j, log_scalars)

    # Brownian-motion covariance on a rooted tree is M diag(l) M^T, where M is
    # the root-to-node branch-incidence matrix and l are branch lengths.
    path_matrix = _path_incidence_matrix(n_nodes, parent_idx, child_idx)
    M = jnp.asarray(path_matrix, dtype=jnp.float64)
    cov = (M * stretched_lengths[None, :]) @ M.T
    cov = cov + jitter * jnp.eye(n_nodes, dtype=jnp.float64)
    return cov


def _validate_bidirectional_edge_shapes(
    rows: jax.Array, cols: jax.Array, base_lengths: jax.Array
) -> None:
    if (
        rows.shape[0] % 2 == 0
        and cols.shape[0] % 2 == 0
        and base_lengths.shape[0] % 2 == 0
    ):
        return
    raise ValueError(
        "Bidirectional edge representation must have an even number of rows"
    )


def _stretched_pair_lengths(
    base_lengths: jax.Array, log_scalars: jax.Array
) -> jax.Array:
    branch_lengths = base_lengths[0::2]
    pair_scalars = 0.5 * (log_scalars[0::2] + log_scalars[1::2])
    return branch_lengths * jnp.exp(pair_scalars)


def _path_incidence_matrix(
    n_nodes: int, parent_idx: np.ndarray, child_idx: np.ndarray
) -> np.ndarray:
    n_branches = int(parent_idx.shape[0])
    children_by_parent: dict[int, list[int]] = {}
    branch_for_child: dict[int, int] = {}
    child_nodes = set()
    for branch_idx, (parent, child) in enumerate(zip(parent_idx, child_idx)):
        p = int(parent)
        c = int(child)
        children_by_parent.setdefault(p, []).append(c)
        branch_for_child[c] = branch_idx
        child_nodes.add(c)

    roots = [node for node in range(n_nodes) if node not in child_nodes]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly one root in rooted tree, found {roots}")
    root = roots[0]

    path_matrix = np.zeros((n_nodes, n_branches), dtype=np.float64)
    stack = [root]
    while stack:
        parent = stack.pop()
        parent_path = path_matrix[parent]
        for child in children_by_parent.get(parent, []):
            path_matrix[child] = parent_path.copy()
            path_matrix[child, branch_for_child[child]] = 1.0
            stack.append(child)
    return path_matrix


def _matrix_pseudoinverse(mat: jax.Array, tol: float = 1e-10) -> jax.Array:
    """Compute Moore-Penrose pseudoinverse using SVD.

    Parameters
    ----------
    mat : jax.Array
        Input matrix.
    tol : float, default=1e-10
        Singular value threshold.

    Returns
    -------
    jax.Array
        Pseudoinverse of matrix.
    """
    return jnp.linalg.pinv(mat, rtol=tol)


# -----------------------------------------------------------------------------
# Elastic phylogenetic kernel wrapper
# -----------------------------------------------------------------------------


class ElasticPhyloKernel:
    """Wrapper for elastic phylogenetic kernel with learnable branch scalars.

    This class encapsulates the tree structure and provides methods to compute
    the phylogenetic covariance matrix under different branch scalars.

    Attributes
    ----------
    rows : np.ndarray
        Source node indices for edges.
    cols : np.ndarray
        Target node indices for edges.
    base_lengths : np.ndarray
        Original branch lengths from the tree.
    n_branches : int
        Number of edges (branches) in the tree.
    n_nodes : int
        Number of nodes in the tree.

    Examples
    --------
    >>> kernel = ElasticPhyloKernel("species_tree.nwk")
    >>> scalars = kernel.init_scalars()  # Start with no stretching
    >>> cov = kernel.compute_covariance(scalars)  # Get covariance matrix
    >>> penalty = kernel.branch_penalty(scalars, weight=0.1)  # L2 penalty
    """

    def __init__(
        self,
        tree_newick: str,
        preserve_underscores: bool = True,
    ):
        """Initialize the elastic kernel from a Newick tree file.

        Parameters
        ----------
        tree_newick : str
            Path to tree file in Newick format.
        preserve_underscores : bool, default=True
            Whether to preserve underscores in taxon labels.
        """
        self.rows, self.cols, self.base_lengths, self.node_to_idx = tree_to_edge_list(
            tree_newick, preserve_underscores=preserve_underscores
        )
        self.n_branches = len(self.base_lengths)
        self.n_nodes = len(self.node_to_idx)
        self._tree_path = tree_newick

        # Validate
        if self.n_branches == 0:
            raise ValueError("Tree has no branches")
        if self.n_nodes < 2:
            raise ValueError("Tree has fewer than 2 nodes")

    def init_scalars(self) -> np.ndarray:
        """Initialize branch scalars at zero (no stretching).

        Returns
        -------
        np.ndarray
            Array of zeros, shape (n_branches,).
        """
        return np.zeros(self.n_branches, dtype=np.float64)

    def compute_covariance(
        self,
        log_branch_scalars: jax.Array | np.ndarray,
        jitter: float = 1e-6,
    ) -> jax.Array:
        """Compute the elastic phylogenetic covariance matrix.

        Parameters
        ----------
        log_branch_scalars : jax.Array or np.ndarray
            Log-scalars for each branch. Zero means no stretching.
        jitter : float, default=1e-6
            Small value added to diagonal for numerical stability.

        Returns
        -------
        jax.Array
            Covariance matrix, shape (n_nodes, n_nodes).
        """
        scalars = self._branch_scalars_jax(log_branch_scalars)
        return elastic_covariance_from_edges(
            self.rows, self.cols, self.base_lengths, scalars, jitter=jitter
        )

    def branch_penalty(
        self,
        log_branch_scalars: jax.Array | np.ndarray,
        weight: float = 0.1,
    ) -> jax.Array:
        """Compute L2 penalty to keep branch scalars near zero.

        This penalty prevents the tree from deviating too far from its
        original form, acting as a regularizer on the branch scalars.

        Parameters
        ----------
        log_branch_scalars : jax.Array or np.ndarray
            Log-scalars for each branch.
        weight : float, default=0.1
            Strength of the L2 penalty.

        Returns
        -------
        jax.Array
            Scalar penalty value.
        """
        scalars = self._branch_scalars_jax(log_branch_scalars)
        return weight * jnp.sum(scalars**2)

    def get_branch_stretch_factors(
        self,
        log_branch_scalars: jax.Array | np.ndarray,
    ) -> np.ndarray:
        """Convert log-scalars to multiplicative stretch factors.

        Parameters
        ----------
        log_branch_scalars : jax.Array or np.ndarray
            Log-scalars for each branch.

        Returns
        -------
        np.ndarray
            Multiplicative factors where:
            - 1.0 means no change
            - > 1.0 means branch is stretched (longer = slower evolution)
            - < 1.0 means branch is shrunk (shorter = faster evolution)
        """
        scalars = self._branch_scalars_numpy(log_branch_scalars)
        return np.exp(scalars)

    def summarize_stretching(
        self,
        log_branch_scalars: jax.Array | np.ndarray,
        threshold: float = 0.1,
    ) -> Dict[str, float]:
        """Summarize the amount of branch stretching in the fitted model.

        Parameters
        ----------
        log_branch_scalars : jax.Array or np.ndarray
            Log-scalars for each branch.
        threshold : float, default=0.1
            Threshold for considering a branch "significantly" stretched.
            Branches with |log_scalar| > threshold are counted.

        Returns
        -------
        dict
            Summary statistics including:
            - n_stretched: number of branches stretched beyond threshold
            - n_shrunk: number of branches shrunk beyond threshold
            - mean_abs_stretch: mean absolute stretch factor
            - max_stretch: maximum stretch factor
            - min_stretch: minimum stretch factor
        """
        factors = self.get_branch_stretch_factors(log_branch_scalars)
        log_scalars = self._branch_scalars_numpy(log_branch_scalars)

        return {
            "n_branches": self.n_branches,
            "n_stretched": int(np.sum(log_scalars > threshold)),
            "n_shrunk": int(np.sum(log_scalars < -threshold)),
            "mean_abs_stretch": float(np.mean(np.abs(factors - 1.0))),
            "max_stretch": float(np.max(factors)),
            "min_stretch": float(np.min(factors)),
            "rms_stretch": float(np.sqrt(np.mean((factors - 1.0) ** 2))),
        }

    def _branch_scalars_jax(
        self, log_branch_scalars: jax.Array | np.ndarray
    ) -> jax.Array:
        scalars = jnp.asarray(log_branch_scalars, dtype=jnp.float64)
        self._validate_branch_scalar_count(scalars)
        return scalars

    def _branch_scalars_numpy(
        self, log_branch_scalars: jax.Array | np.ndarray
    ) -> np.ndarray:
        scalars = np.asarray(log_branch_scalars, dtype=np.float64)
        self._validate_branch_scalar_count(scalars)
        return scalars

    def _validate_branch_scalar_count(self, scalars) -> None:
        if scalars.shape[0] != self.n_branches:
            raise ValueError(
                f"Expected {self.n_branches} scalars, got {scalars.shape[0]}"
            )


__all__ = [
    "tree_to_edge_list",
    "elastic_covariance_from_edges",
    "ElasticPhyloKernel",
]
