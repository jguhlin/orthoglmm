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


def create_relatedness_matrix(
    species_tree_file: str, output_matrix_file: str, output_species_file: str
) -> None:
    """Create a standardized phylogenetic relatedness matrix from a species tree."""

    print("--- Creating Phylogenetic Relatedness Matrix ---")
    print(f"Loading species tree from: {species_tree_file}")

    tree = load_phylogenetic_tree(species_tree_file)

    print("Checking if tree is ultrametric...")
    distances = [leaf.distance_from_root() for leaf in tree.leaf_node_iter()]
    if not np.allclose(distances, distances[0]):
        if hasattr(tree, "ultrametrize_nnls"):
            print("Tree is not ultrametric. Converting using NNLS (DendroPy >=4.5).")
            tree.ultrametrize_nnls()
        else:
            print(
                "Tree is not ultrametric and ultrametrize_nnls is unavailable. "
                "Applying tip-extension ultrametricization."
            )
            tree.calc_node_root_distances()
            max_dist = max(leaf.root_distance for leaf in tree.leaf_node_iter())
            for leaf in tree.leaf_node_iter():
                delta = max_dist - leaf.root_distance
                edge_len = leaf.edge.length if leaf.edge.length is not None else 0.0
                leaf.edge.length = edge_len + max(delta, 0.0)
            tree.calc_node_root_distances()
    else:
        print("Tree is already ultrametric.")

    leaf_nodes = list(tree.leaf_node_iter())
    species_names = [leaf.taxon.label for leaf in leaf_nodes]
    taxa = [leaf.taxon for leaf in leaf_nodes]
    n_species = len(species_names)
    print(f"Found {n_species} species in the tree.")

    root_dists = {leaf.taxon: leaf.distance_from_root() for leaf in leaf_nodes}
    pdm = tree.phylogenetic_distance_matrix()
    cov_matrix = np.zeros((n_species, n_species))

    for i, taxon1 in enumerate(taxa):
        for j, taxon2 in enumerate(taxa):
            dist = pdm.distance(taxon1, taxon2)
            cov_matrix[i, j] = (root_dists[taxon1] + root_dists[taxon2] - dist) / 2.0

    eigvals = np.linalg.eigvalsh(cov_matrix)
    min_eig = eigvals.min()
    if min_eig < 0:
        cov_matrix += np.eye(n_species) * (-min_eig + 1e-8)

    diag_inv_sqrt = 1.0 / np.sqrt(np.diag(cov_matrix))
    corr_matrix = cov_matrix * np.outer(diag_inv_sqrt, diag_inv_sqrt)
    corr_matrix = (corr_matrix + corr_matrix.T) / 2.0

    print(f"Saving correlation matrix to: {output_matrix_file}")
    np.savetxt(output_matrix_file, corr_matrix, delimiter="\t")

    print(f"Saving species list to: {output_species_file}")
    np.savetxt(output_species_file, species_names, fmt="%s")

    print("--- Matrix generation complete. ---")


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
