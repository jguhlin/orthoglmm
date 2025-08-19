#!/usr/bin/env python3
"""
Generate new phylogenetic relatedness matrix from the new species tree
"""

import numpy as np
import jax.numpy as jnp
from orthoglmm.phylo_relatedness.phylo_relatedness import (
    load_phylogenetic_tree, 
    build_cophenetic_matrix, 
    convert_distances_to_covariances, 
    project_to_psd
)

def main():
    print("🌳 Generating new phylogenetic relatedness matrix...")
    
    # Load the new species tree
    print("1. Loading species tree: data/jun18_stag_tree.tre")
    tree = load_phylogenetic_tree("data/jun18_stag_tree.tre")
    
    # Get species names from tree
    species_names = [taxon.label for taxon in tree.taxon_namespace]
    print(f"   Found {len(species_names)} species in tree")
    
    # Build cophenetic matrix
    print("2. Building cophenetic distance matrix...")
    D = build_cophenetic_matrix(tree)
    print(f"   Distance matrix shape: {D.shape}")
    
    # Convert to covariances
    print("3. Converting distances to covariances (Brownian Motion model)...")
    G = convert_distances_to_covariances(D)
    
    # Project to PSD
    print("4. Projecting to positive semi-definite...")
    P = project_to_psd(jnp.array(G))
    
    # Save species list
    print("5. Saving files...")
    with open("species_names_new.txt", "w") as f:
        for species in species_names:
            f.write(f"{species}\n")
    print(f"   ✅ Species list: species_names_new.txt ({len(species_names)} species)")
    
    # Save covariance matrix
    np.savetxt("covariance_matrix_new.txt", P, fmt="%.10f")
    print(f"   ✅ Covariance matrix: covariance_matrix_new.txt ({P.shape[0]}x{P.shape[1]})")
    
    # Save some diagnostics
    print("\n📊 Matrix diagnostics:")
    print(f"   Matrix rank: {np.linalg.matrix_rank(P)}")
    print(f"   Minimum eigenvalue: {np.min(np.linalg.eigvals(P)):.2e}")
    print(f"   Maximum eigenvalue: {np.max(np.linalg.eigvals(P)):.2e}")
    print(f"   Condition number: {np.linalg.cond(P):.2e}")
    
    print("\n🎉 New phylogenetic relatedness matrix generated successfully!")
    print("   Use these files for analyses:")
    print("   - species_names_new.txt")
    print("   - covariance_matrix_new.txt")

if __name__ == "__main__":
    main()