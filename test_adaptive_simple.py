#!/usr/bin/env python3
"""
Simple test of the adaptive approach focusing on the core concepts
"""

import numpy as np
import pandas as pd
import jax.numpy as jnp
import dendropy
from pathlib import Path

def test_effective_sample_size():
    """Test effective sample size calculation"""
    print("🧪 Testing effective sample size calculation...")
    
    # Load our covariance matrix
    P = np.loadtxt('covariance_matrix.txt')
    print(f"   Matrix shape: {P.shape}")
    print(f"   Condition number: {np.linalg.cond(P):.2e}")
    
    # Calculate eigenspectrum
    eigenvals = np.linalg.eigvals(P)
    eigenvals = eigenvals[eigenvals > 0]
    eigenvals = np.sort(eigenvals)[::-1]  # Descending order
    
    print(f"   Total eigenvalues: {len(eigenvals)}")
    print(f"   Positive eigenvalues: {np.sum(eigenvals > 0)}")
    print(f"   Top 5 eigenvalues: {eigenvals[:5]}")
    print(f"   Bottom 5 eigenvalues: {eigenvals[-5:]}")
    
    # Effective sample size methods
    eigenval_threshold = 0.01 * eigenvals.max()
    effective_n_01 = np.sum(eigenvals > eigenval_threshold)
    
    eigenval_threshold_001 = 0.001 * eigenvals.max()
    effective_n_001 = np.sum(eigenvals > eigenval_threshold_001)
    
    # Participation ratio
    participation_ratio = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    
    print(f"\n   Effective sample size (1% threshold): {effective_n_01}")
    print(f"   Effective sample size (0.1% threshold): {effective_n_001}")
    print(f"   Participation ratio: {participation_ratio:.1f}")
    
    # Show cumulative variance explained
    cumvar = np.cumsum(eigenvals) / eigenvals.sum()
    n_90 = np.searchsorted(cumvar, 0.9) + 1
    n_95 = np.searchsorted(cumvar, 0.95) + 1
    n_99 = np.searchsorted(cumvar, 0.99) + 1
    
    print(f"   Eigenvalues explaining 90% variance: {n_90}")
    print(f"   Eigenvalues explaining 95% variance: {n_95}")
    print(f"   Eigenvalues explaining 99% variance: {n_99}")

def test_small_clade_subset():
    """Test building subset matrices for small clades"""
    print("\n🌿 Testing small clade subset matrices...")
    
    # Load data
    P = np.loadtxt('covariance_matrix.txt')
    with open('species_names.txt', 'r') as f:
        all_species = [line.strip() for line in f]
    
    # Simulate different clade sizes
    clade_sizes = [3, 5, 10, 20, 50]
    
    for clade_size in clade_sizes:
        print(f"\n   Testing clade size: {clade_size}")
        
        # Random subset of species (simulating a clade)
        np.random.seed(42)
        clade_indices = np.random.choice(len(all_species), clade_size, replace=False)
        
        # All other species are outgroup
        outgroup_indices = [i for i in range(len(all_species)) if i not in clade_indices]
        
        # Build subset matrix
        all_indices = list(clade_indices) + outgroup_indices
        P_subset = P[np.ix_(all_indices, all_indices)]
        
        # Calculate properties
        cond_num = np.linalg.cond(P_subset)
        eigenvals = np.linalg.eigvals(P_subset)
        eigenvals = eigenvals[eigenvals > 0]
        
        effective_n = np.sum(eigenvals > 0.01 * eigenvals.max())
        participation = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
        
        print(f"     Subset matrix: {P_subset.shape}")
        print(f"     Condition number: {cond_num:.2e}")
        print(f"     Effective n (1%): {effective_n:.1f}")
        print(f"     Participation ratio: {participation:.1f}")
        print(f"     Reduction factor: {clade_size / effective_n:.1f}x")

def test_tree_loading():
    """Test loading and parsing tree structure"""
    print("\n🌳 Testing tree loading...")
    
    tree_file = "data/OG0001002_tree.txt"
    if not Path(tree_file).exists():
        print(f"   Tree file not found: {tree_file}")
        return
    
    # Load tree
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    
    print(f"   Tree loaded successfully")
    print(f"   Total nodes: {len(tree.nodes())}")
    print(f"   Leaf nodes: {len(tree.leaf_nodes())}")
    print(f"   Internal nodes: {len(tree.internal_nodes())}")
    
    # Check first few internal nodes
    internal_nodes = [node for node in tree.internal_nodes() if node != tree.seed_node]
    print(f"   Non-root internal nodes: {len(internal_nodes)}")
    
    for i, node in enumerate(internal_nodes[:5]):
        leaf_count = len(list(node.leaf_nodes()))
        leaf_names = [leaf.taxon.label for leaf in node.leaf_nodes()][:3]
        print(f"     Node {i+1}: {leaf_count} leaves, e.g. {leaf_names}")

def main():
    print("🔬 Testing Adaptive Phylogenetic GWAS Components")
    
    test_effective_sample_size()
    test_small_clade_subset()
    test_tree_loading()
    
    print("\n✅ Testing complete!")

if __name__ == "__main__":
    main()