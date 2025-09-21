"""
Phylogenetic Relatedness Module
"""

import dendropy
import numpy as np
import jax.numpy as jnp


def load_phylogenetic_tree(tree_path: str) -> dendropy.Tree:
    """
    Load a phylogenetic tree from a file.

    Args:
        tree_path: Path to the tree file (Newick format)

    Returns:
        dendropy.Tree: The loaded phylogenetic tree
    """
    tree = dendropy.Tree.get(path=tree_path, schema="newick", preserve_underscores=True)
    return tree


def build_patristic_distance_matrix(tree: dendropy.Tree) -> np.ndarray:
    """
    Build a patristic distance matrix from a phylogenetic tree.

    Args:
        tree: The phylogenetic tree

    Returns:
        np.ndarray: The patristic distance matrix
    """
    species = [leaf.taxon for leaf in tree.leaf_node_iter()]
    n = len(species)
    D = np.zeros((n, n))

    pdm = tree.phylogenetic_distance_matrix()
    for i, s1 in enumerate(species):
        for j, s2 in enumerate(species):
            D[i, j] = pdm.distance(s1, s2)

    return D


def convert_distances_to_covariances(D: np.ndarray) -> np.ndarray:
    """
    Convert distances to covariances under a Brownian Motion model.

    This assumes that the maximum distance T corresponds to the root of the tree.
    The covariance is then proportional to the shared time.

    Args:
        D: Distance matrix

    Returns:
        np.ndarray: Covariance matrix
    """
    T = D.max()
    if T == 0:
        return np.eye(D.shape[0])  # Avoid division by zero for empty/single-node trees
    G = T - D
    G /= T  # Standardize to a correlation matrix
    return G


def project_to_psd(P: jnp.ndarray, epsilon: float = 1e-4) -> jnp.ndarray:
    """
    Project a matrix to the Positive Semi-Definite (PSD) cone.

    Args:
        P: Matrix to project
        epsilon: Minimum eigenvalue threshold

    Returns:
        jnp.ndarray: Projected PSD matrix
    """
    eigvals, eigvecs = jnp.linalg.eigh(P)
    eigvals_clipped = jnp.maximum(eigvals, epsilon)
    return eigvecs @ jnp.diag(eigvals_clipped) @ eigvecs.T
