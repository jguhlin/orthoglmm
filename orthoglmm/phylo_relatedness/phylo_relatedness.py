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


def build_cophenetic_matrix(tree: dendropy.Tree) -> np.ndarray:
    """
    Build a cophenetic matrix of MRCA-distances from a phylogenetic tree.

    Args:
        tree: The phylogenetic tree

    Returns:
        np.ndarray: The cophenetic matrix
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
    Convert distances to covariances under Brownian Motion model.

    Args:
        D: Distance matrix

    Returns:
        np.ndarray: Covariance matrix
    """
    T = D.max()
    G = T - D
    G /= np.diag(G)[:, None]  # Standardize to have diagonal = 1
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
