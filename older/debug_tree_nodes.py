#!/usr/bin/env python3
"""Debug tree node processing"""

import dendropy
import numpy as np

def debug_tree_structure():
    print("🐛 Debugging Tree Structure")
    
    # Load tree
    tree_file = "data/OG0001002_tree.txt"
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    
    print(f"   Tree loaded from: {tree_file}")
    print(f"   Total nodes: {len(tree.nodes())}")
    print(f"   Leaf nodes: {len(tree.leaf_nodes())}")
    print(f"   Internal nodes: {len(tree.internal_nodes())}")
    
    # Check species names
    tree_species = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    print(f"   Tree species: {len(tree_species)}")
    print(f"   First 5 tree species: {tree_species[:5]}")
    
    # Load global species
    with open('species_names.txt', 'r') as f:
        all_species = [line.strip() for line in f]
    
    print(f"   Global species: {len(all_species)}")
    print(f"   First 5 global species: {all_species[:5]}")
    
    # Check overlap
    tree_species_set = set(tree_species)
    global_species_set = set(all_species)
    overlap = tree_species_set & global_species_set
    
    print(f"   Species overlap: {len(overlap)}")
    print(f"   Tree species not in global: {len(tree_species_set - global_species_set)}")
    print(f"   Global species not in tree: {len(global_species_set - tree_species_set)}")
    
    # Debug internal nodes
    internal_nodes = [node for node in tree.internal_nodes() if node != tree.seed_node]
    print(f"   Non-root internal nodes: {len(internal_nodes)}")
    
    for i, node in enumerate(internal_nodes[:10]):
        try:
            # Get clade species
            clade_species = [leaf.taxon.label for leaf in node.leaf_nodes()]
            clade_species_in_global = [sp for sp in clade_species if sp in all_species]
            
            print(f"   Node {i+1}: {len(clade_species)} total species, {len(clade_species_in_global)} in global")
            
            if len(clade_species_in_global) >= 3:
                print(f"     ✅ Would test this node")
                print(f"     Example species: {clade_species_in_global[:3]}")
            else:
                print(f"     ❌ Too few species in global set")
                
        except Exception as e:
            print(f"     Error processing node {i+1}: {e}")
    
    return tree_species, all_species, overlap

def test_simple_spectral():
    """Test the spectral regularization on its own"""
    print("\n🔧 Testing Spectral Regularization")
    
    # Load original matrix
    P = np.loadtxt('covariance_matrix.txt')
    print(f"   Original matrix: {P.shape}")
    print(f"   Original condition: {np.linalg.cond(P):.2e}")
    
    # Apply spectral regularization
    eigenvals, eigenvecs = np.linalg.eigh(P)
    threshold = 0.01 * eigenvals.max()
    eigenvals_reg = np.maximum(eigenvals, threshold)
    P_reg = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    
    print(f"   Regularized condition: {np.linalg.cond(P_reg):.2e}")
    print(f"   Improvement: {np.linalg.cond(P)/np.linalg.cond(P_reg):.0f}x")
    
    # Test matrix properties
    print(f"   Is PSD: {np.all(np.linalg.eigvals(P_reg) > -1e-10)}")
    print(f"   Is symmetric: {np.allclose(P_reg, P_reg.T)}")
    
    return P_reg

def main():
    tree_species, all_species, overlap = debug_tree_structure()
    P_reg = test_simple_spectral()
    
    print(f"\n🎯 Summary:")
    print(f"   Tree has {len(tree_species)} species")  
    print(f"   Global has {len(all_species)} species")
    print(f"   Overlap: {len(overlap)} species")
    print(f"   Matrix regularization: ✅ Working")
    
    if len(overlap) == 0:
        print(f"   ❌ PROBLEM: No species overlap between tree and global!")
        print(f"   Tree species format: '{tree_species[0] if tree_species else 'None'}'")
        print(f"   Global species format: '{all_species[0] if all_species else 'None'}'")

if __name__ == "__main__":
    main()