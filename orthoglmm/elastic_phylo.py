"""Elastic phylogenetic kernel with learnable branch scalars.

This module provides tools for fitting phylogenetic GLMMs where branch lengths
can be stretched or shrunk based on trait data. This allows the phylogeny to
adapt to heterogeneous evolutionary rates across lineages.

The key innovation is treating branch scalars as learnable parameters that are
optimized jointly with the GLMM parameters, with an L2 penalty to prevent
overfitting and keep the tree close to its original form.
"""

from __future__ import annotations

import warnings
from typing import Tuple, Dict, Optional, Literal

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
    try:
        tree = dendropy.Tree.get(
            path=tree_newick,
            schema="newick",
            preserve_underscores=preserve_underscores,
            rooting="force-rooted",
        )
    except Exception as e:
        raise ValueError(f"Failed to parse tree from {tree_newick}: {e}")

    # Assign indices to all nodes via postorder traversal
    node_to_idx = {}
    nodes_list = []
    for idx, node in enumerate(tree.postorder_node_iter()):
        # For internal nodes without labels, generate an ID
        label = _get_node_label(node)
        if label is None:
            label = f"internal_{idx}"
        node_to_idx[label] = idx
        nodes_list.append(node)

    n_nodes = len(node_to_idx)
    if n_nodes == 0:
        raise ValueError("Tree has no nodes with labels")

    # Extract edges (bidirectional for symmetry)
    rows_list = []
    cols_list = []
    lengths_list = []

    for edge in tree.postorder_edge_iter():
        parent = edge.head_node
        child = edge.tail_node

        # Find indices by looking up nodes in our list
        try:
            parent_idx = nodes_list.index(parent)
            child_idx = nodes_list.index(child)
        except ValueError:
            continue

        # Get branch length
        length = edge.length if edge.length is not None else 0.0

        # Add both directions for symmetry
        rows_list.extend([parent_idx, child_idx])
        cols_list.extend([child_idx, parent_idx])
        lengths_list.extend([length, length])

    if not rows_list:
        raise ValueError("No edges extracted from tree")

    rows = np.array(rows_list, dtype=np.int32)
    cols = np.array(cols_list, dtype=np.int32)
    base_lengths = np.array(lengths_list, dtype=np.float64)

    return rows, cols, base_lengths, node_to_idx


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
    # Convert inputs to JAX arrays
    rows_j = jnp.asarray(rows, dtype=jnp.int32)
    cols_j = jnp.asarray(cols, dtype=jnp.int32)
    base_lengths_j = jnp.asarray(base_lengths, dtype=jnp.float64)
    log_scalars = jnp.asarray(log_branch_scalars, dtype=jnp.float64)

    # Compute stretched lengths: l = t * exp(theta)
    stretched_lengths = base_lengths_j * jnp.exp(log_scalars)

    # Convert lengths to weights (inverse, with small epsilon)
    epsilon = 1e-8
    weights = 1.0 / (stretched_lengths + epsilon)

    # Number of nodes (max index + 1)
    n_nodes = int(jnp.max(jnp.concatenate([rows_j, cols_j]))) + 1

    # Build weighted adjacency matrix
    # Using scatter_add for sparse accumulation
    adjacency = jnp.zeros((n_nodes, n_nodes), dtype=jnp.float64)
    adjacency = adjacency.at[rows_j, cols_j].set(weights)

    # Degree matrix (sum of weights per node)
    degrees = jnp.sum(adjacency, axis=1)

    # Graph Laplacian: L = D - A
    laplacian = jnp.diag(degrees) - adjacency

    # Add jitter to diagonal for numerical stability
    laplacian_reg = laplacian + jitter * jnp.eye(n_nodes, dtype=jnp.float64)

    # Covariance is pseudoinverse of Laplacian
    # For a tree, this is equivalent to the covariance under Brownian motion
    try:
        cov = _matrix_pseudoinverse(laplacian_reg)
    except Exception:
        # Fallback: use regular inverse with more jitter
        cov = jnp.linalg.inv(laplacian_reg + 1e-4 * jnp.eye(n_nodes, dtype=jnp.float64))

    return cov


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
    s, u, v = jax.linalg.svd(mat, full_matrices=False)
    # Invert non-zero singular values
    s_inv = jnp.where(s > tol, 1.0 / s, 0.0)
    return v.T @ jnp.diag(s_inv) @ u.T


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
        scalars = jnp.asarray(log_branch_scalars, dtype=jnp.float64)

        if scalars.shape[0] != self.n_branches:
            raise ValueError(
                f"Expected {self.n_branches} scalars, got {scalars.shape[0]}"
            )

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
        scalars = jnp.asarray(log_branch_scalars, dtype=jnp.float64)
        return weight * jnp.sum(scalars ** 2)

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
        scalars = np.asarray(log_branch_scalars, dtype=np.float64)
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
        log_scalars = np.asarray(log_branch_scalars, dtype=np.float64)

        return {
            "n_branches": self.n_branches,
            "n_stretched": int(np.sum(log_scalars > threshold)),
            "n_shrunk": int(np.sum(log_scalars < -threshold)),
            "mean_abs_stretch": float(np.mean(np.abs(factors - 1.0))),
            "max_stretch": float(np.max(factors)),
            "min_stretch": float(np.min(factors)),
            "rms_stretch": float(np.sqrt(np.mean((factors - 1.0) ** 2))),
        }


__all__ = [
    "tree_to_edge_list",
    "elastic_covariance_from_edges",
    "ElasticPhyloKernel",
]
