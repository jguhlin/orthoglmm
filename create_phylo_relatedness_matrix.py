
import argparse
import dendropy
import numpy as np

def create_relatedness_matrix(species_tree_file: str, output_matrix_file: str, output_species_file: str):
    """
    Calculates a phylogenetic relatedness (covariance) matrix from a species tree.

    Args:
        species_tree_file: Path to the Newick file for the species tree.
        output_matrix_file: Path to save the output covariance matrix.
        output_species_file: Path to save the list of species.
    """
    print(f"--- Creating Phylogenetic Relatedness Matrix ---")
    print(f"Loading species tree from: {species_tree_file}")

    # 1. Load the phylogenetic tree using dendropy
    tree = dendropy.Tree.get(
        path=species_tree_file, schema="newick", preserve_underscores=True
    )

    # 2. Check for ultrametricity and convert if necessary
    print("Checking if tree is ultrametric...")
    distances = [leaf.distance_from_root() for leaf in tree.leaf_node_iter()]
    if not np.allclose(distances, distances[0]):
        if hasattr(tree, "ultrametrize_nnls"):
            print("Tree is not ultrametric. Converting using NNLS (DendroPy >=4.5).")
            tree.ultrametrize_nnls()
        else:
            print("Tree is not ultrametric and ultrametrize_nnls is unavailable. Applying tip-extension ultrametricization.")
            tree.calc_node_root_distances()
            max_dist = max(leaf.root_distance for leaf in tree.leaf_node_iter())
            for leaf in tree.leaf_node_iter():
                delta = max_dist - leaf.root_distance
                edge_len = leaf.edge.length if leaf.edge.length is not None else 0.0
                leaf.edge.length = edge_len + max(delta, 0.0)
            tree.calc_node_root_distances()
    else:
        print("Tree is already ultrametric.")

    # Get a list of leaf nodes and associated taxa
    leaf_nodes = list(tree.leaf_node_iter())
    species_names = [leaf.taxon.label for leaf in leaf_nodes]
    taxa = [leaf.taxon for leaf in leaf_nodes]
    n_species = len(species_names)
    print(f"Found {n_species} species in the tree.")

    # 3. Compute distances from the root to each tip
    root_dists = {leaf.taxon: leaf.distance_from_root() for leaf in leaf_nodes}

    # 4. Calculate the patristic distance matrix (phylogenetic distances)
    pdm = tree.phylogenetic_distance_matrix()
    cov_matrix = np.zeros((n_species, n_species))

    for i, taxon1 in enumerate(taxa):
        for j, taxon2 in enumerate(taxa):
            dist = pdm.distance(taxon1, taxon2)
            cov_matrix[i, j] = (root_dists[taxon1] + root_dists[taxon2] - dist) / 2.0

    # Numerical stability: ensure the matrix is positive semi-definite
    eigvals = np.linalg.eigvalsh(cov_matrix)
    min_eig = eigvals.min()
    if min_eig < 0:
        cov_matrix += np.eye(n_species) * (-min_eig + 1e-8)

    # 5. Standardize the covariance matrix so the diagonal elements are 1.
    # This converts it to a correlation matrix, which is common for these analyses.
    diag_inv_sqrt = 1.0 / np.sqrt(np.diag(cov_matrix))
    corr_matrix = cov_matrix * np.outer(diag_inv_sqrt, diag_inv_sqrt)

    # Ensure the matrix is perfectly symmetrical after floating point operations
    corr_matrix = (corr_matrix + corr_matrix.T) / 2.0

    # 6. Save the outputs
    print(f"Saving correlation matrix to: {output_matrix_file}")
    np.savetxt(output_matrix_file, corr_matrix, delimiter="\t")

    print(f"Saving species list to: {output_species_file}")
    np.savetxt(output_species_file, species_names, fmt="%s")

    print("--- Matrix generation complete. ---")

def main():
    parser = argparse.ArgumentParser(
        description="Create a phylogenetic relatedness matrix from a species tree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species_tree", default="species_tree.nwk",
                        help="Path to the input species tree file in Newick format.")
    parser.add_argument("--output_matrix", default="phylo_relatedness_matrix.tsv",
                        help="Path for the output phylogenetic relatedness matrix file.")
    parser.add_argument("--output_species", default="species_list.txt",
                        help="Path for the output species list file.")
    
    args = parser.parse_args()

    create_relatedness_matrix(
        args.species_tree, 
        args.output_matrix, 
        args.output_species
    )

if __name__ == "__main__":
    main()
