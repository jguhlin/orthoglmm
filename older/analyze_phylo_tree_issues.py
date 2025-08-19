#!/usr/bin/env python3
"""
Analyze phylogenetic tree issues and explore potential improvements.

This script examines:
1. Why the tree produces such poor covariance matrices
2. Whether this is intrinsic to the biology or a methodological issue
3. Potential improvements to tree construction or usage
"""

import numpy as np
import dendropy
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import pandas as pd
from collections import defaultdict

def analyze_tree_structure(tree_file):
    """Comprehensive analysis of tree structure issues"""
    print(f"🌳 Analyzing Phylogenetic Tree: {tree_file}")
    print("=" * 60)
    
    # Load tree
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    
    # Basic statistics
    print(f"\n📊 Tree Statistics:")
    print(f"   Total nodes: {len(tree.nodes())}")
    print(f"   Leaf nodes (species): {len(tree.leaf_nodes())}")
    print(f"   Internal nodes: {len(tree.internal_nodes())}")
    
    # Analyze branch lengths
    branch_lengths = []
    negative_branches = []
    zero_branches = []
    
    for edge in tree.edges():
        if edge.length is not None:
            branch_lengths.append(edge.length)
            if edge.length < 0:
                negative_branches.append(edge)
            elif edge.length == 0:
                zero_branches.append(edge)
    
    branch_lengths = np.array(branch_lengths)
    
    print(f"\n🔍 Branch Length Analysis:")
    print(f"   Total branches: {len(branch_lengths)}")
    print(f"   Negative branches: {len(negative_branches)} ({len(negative_branches)/len(branch_lengths)*100:.1f}%)")
    print(f"   Zero branches: {len(zero_branches)} ({len(zero_branches)/len(branch_lengths)*100:.1f}%)")
    print(f"   Branch length range: [{branch_lengths.min():.6f}, {branch_lengths.max():.6f}]")
    print(f"   Mean branch length: {branch_lengths.mean():.6f}")
    print(f"   Median branch length: {np.median(branch_lengths):.6f}")
    print(f"   Std dev: {branch_lengths.std():.6f}")
    
    # Analyze tree imbalance
    print(f"\n🌿 Tree Balance Analysis:")
    
    # Calculate imbalance metrics
    def calculate_subtree_sizes(node):
        if node.is_leaf():
            return 1
        return sum(calculate_subtree_sizes(child) for child in node.child_node_iter())
    
    imbalance_scores = []
    for node in tree.internal_nodes():
        if len(node.child_nodes()) == 2:  # Binary node
            left_size = calculate_subtree_sizes(node.child_nodes()[0])
            right_size = calculate_subtree_sizes(node.child_nodes()[1])
            imbalance = abs(left_size - right_size) / (left_size + right_size)
            imbalance_scores.append(imbalance)
    
    if imbalance_scores:
        print(f"   Mean imbalance score: {np.mean(imbalance_scores):.3f}")
        print(f"   Max imbalance score: {np.max(imbalance_scores):.3f}")
        print(f"   Highly imbalanced nodes (>0.8): {sum(s > 0.8 for s in imbalance_scores)}")
    
    # Analyze pairwise distances
    print(f"\n📏 Pairwise Distance Analysis:")
    pdm = tree.phylogenetic_distance_matrix()
    taxa = tree.taxon_namespace
    
    distances = []
    for i, t1 in enumerate(taxa):
        for j, t2 in enumerate(taxa):
            if i < j:
                distances.append(pdm.distance(t1, t2))
    
    distances = np.array(distances)
    print(f"   Number of pairwise distances: {len(distances)}")
    print(f"   Distance range: [{distances.min():.6f}, {distances.max():.6f}]")
    print(f"   Mean distance: {distances.mean():.6f}")
    print(f"   Distance std dev: {distances.std():.6f}")
    
    # Check for clusters of nearly identical species
    very_close_pairs = sum(1 for d in distances if d < 0.001)
    print(f"   Very close pairs (d < 0.001): {very_close_pairs}")
    
    # Analyze the covariance matrix properties
    print(f"\n🔬 Covariance Matrix Analysis:")
    
    # Build covariance matrix
    n_taxa = len(taxa)
    cov_matrix = np.zeros((n_taxa, n_taxa))
    
    # Estimate root distances
    root_distances = []
    for taxon in taxa:
        # Average distance to all others as proxy for root distance
        dists = [pdm.distance(taxon, other) for other in taxa if other != taxon]
        root_distances.append(np.mean(dists))
    
    # Build covariance under Brownian motion
    for i, t1 in enumerate(taxa):
        for j, t2 in enumerate(taxa):
            if i == j:
                cov_matrix[i, j] = root_distances[i]
            else:
                shared = (root_distances[i] + root_distances[j] - pdm.distance(t1, t2)) / 2
                cov_matrix[i, j] = max(0, shared)
    
    # Analyze eigenspectrum
    eigenvals = np.linalg.eigvals(cov_matrix)
    eigenvals = np.sort(eigenvals)[::-1]
    
    print(f"   Matrix rank: {np.linalg.matrix_rank(cov_matrix)}")
    print(f"   Condition number: {np.linalg.cond(cov_matrix):.2e}")
    print(f"   Top 5 eigenvalues: {eigenvals[:5]}")
    print(f"   Bottom 5 eigenvalues: {eigenvals[-5:]}")
    
    # Effective rank metrics
    participation_ratio = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    eigenval_01 = np.sum(eigenvals > 0.01 * eigenvals.max())
    eigenval_001 = np.sum(eigenvals > 0.001 * eigenvals.max())
    
    print(f"   Participation ratio: {participation_ratio:.1f}")
    print(f"   Effective rank (1% threshold): {eigenval_01}")
    print(f"   Effective rank (0.1% threshold): {eigenval_001}")
    
    # Cumulative variance
    cumvar = np.cumsum(eigenvals) / eigenvals.sum()
    n_90 = np.searchsorted(cumvar, 0.9) + 1
    n_95 = np.searchsorted(cumvar, 0.95) + 1
    n_99 = np.searchsorted(cumvar, 0.99) + 1
    
    print(f"   Components for 90% variance: {n_90}")
    print(f"   Components for 95% variance: {n_95}")
    print(f"   Components for 99% variance: {n_99}")
    
    return tree, cov_matrix, eigenvals

def diagnose_tree_problems(tree, cov_matrix):
    """Diagnose specific problems with the tree"""
    print(f"\n🔍 Diagnosing Tree Problems:")
    print("=" * 60)
    
    # Problem 1: Star-like phylogeny
    print(f"\n1. Star Phylogeny Check:")
    
    # Get root
    root = tree.seed_node
    if root:
        root_children = len(root.child_nodes())
        print(f"   Root has {root_children} direct children")
        if root_children > 10:
            print(f"   ⚠️  Potential star-like phylogeny at root!")
    
    # Check for polytomies
    polytomies = []
    for node in tree.internal_nodes():
        if len(node.child_nodes()) > 2:
            polytomies.append((node, len(node.child_nodes())))
    
    if polytomies:
        print(f"   Found {len(polytomies)} polytomies (non-binary nodes)")
        print(f"   Largest polytomy: {max(p[1] for p in polytomies)} children")
    
    # Problem 2: Comb-like structure
    print(f"\n2. Comb Structure Check:")
    
    # Check for ladder-like patterns
    max_chain_length = 0
    current_node = tree.seed_node
    while current_node and len(current_node.child_nodes()) > 0:
        children = current_node.child_nodes()
        # Follow the child with fewer descendants (ladder)
        if len(children) == 2:
            sizes = [len(list(c.leaf_nodes())) for c in children]
            if min(sizes) == 1:  # One child is a single leaf
                max_chain_length += 1
                current_node = children[0] if sizes[0] > 1 else children[1]
            else:
                break
        else:
            break
    
    print(f"   Maximum ladder chain: {max_chain_length} nodes")
    if max_chain_length > 20:
        print(f"   ⚠️  Strong comb-like structure detected!")
    
    # Problem 3: Clusters of nearly identical species
    print(f"\n3. Species Clustering Analysis:")
    
    # Find clusters of very similar species
    threshold = 0.01  # Very close species
    pdm = tree.phylogenetic_distance_matrix()
    taxa = list(tree.taxon_namespace)
    
    clusters = []
    used = set()
    
    for i, t1 in enumerate(taxa):
        if i in used:
            continue
        cluster = [i]
        for j, t2 in enumerate(taxa[i+1:], i+1):
            if pdm.distance(t1, t2) < threshold:
                cluster.append(j)
                used.add(j)
        if len(cluster) > 1:
            clusters.append(cluster)
            used.add(i)
    
    print(f"   Found {len(clusters)} clusters of nearly identical species")
    if clusters:
        largest_cluster = max(clusters, key=len)
        print(f"   Largest cluster: {len(largest_cluster)} species")
        print(f"   Species in largest cluster: {[taxa[i].label for i in largest_cluster[:5]]}...")
    
    # Problem 4: Long branch attraction
    print(f"\n4. Long Branch Analysis:")
    
    branch_lengths = []
    for edge in tree.edges():
        if edge.length is not None and edge.length > 0:
            branch_lengths.append(edge.length)
    
    if branch_lengths:
        branch_lengths = np.array(branch_lengths)
        mean_length = branch_lengths.mean()
        outliers = branch_lengths > mean_length + 3 * branch_lengths.std()
        
        print(f"   Branches > 3 std dev from mean: {outliers.sum()}")
        if outliers.sum() > 0:
            print(f"   ⚠️  Long branch attraction possible!")
            print(f"   Longest branches: {np.sort(branch_lengths)[-5:]}")

def suggest_improvements():
    """Suggest improvements for phylogenetic analysis"""
    print(f"\n💡 Suggested Improvements:")
    print("=" * 60)
    
    print("""
1. **Tree Construction Improvements:**
   - Use multiple genes/markers for more robust phylogeny
   - Apply clock models to enforce temporal constraints
   - Use coalescent-based methods for recent divergences
   - Consider removing highly similar species (< 0.1% divergence)
   
2. **Data Preprocessing:**
   - Remove species with excessive missing data
   - Subsample redundant species from overrepresented clades
   - Use outgroup rooting to improve deep branches
   - Apply branch length transformations (e.g., log, square root)
   
3. **Alternative Covariance Models:**
   - Ornstein-Uhlenbeck (OU) model instead of Brownian Motion
   - Pagel's lambda transformation for phylogenetic signal
   - Early burst models for adaptive radiations
   - Mixed models with both phylogenetic and ecological components
   
4. **Statistical Approaches:**
   - Use phylogenetic PCA to reduce dimensionality
   - Apply phylogenetic independent contrasts
   - Consider phylogenetic generalized least squares (PGLS)
   - Use threshold models for binary traits
   
5. **Practical Solutions:**
   - Focus on well-supported clades (bootstrap > 70%)
   - Test at genus or family level instead of species
   - Use sliding window approach along phylogeny
   - Implement phylogenetic permutation tests
""")

def create_visualization(tree, cov_matrix, eigenvals, output_prefix="phylo_analysis"):
    """Create diagnostic visualizations"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Eigenvalue spectrum
    ax1.semilogy(eigenvals, 'o-', markersize=3)
    ax1.set_xlabel('Eigenvalue Index')
    ax1.set_ylabel('Eigenvalue (log scale)')
    ax1.set_title('Eigenvalue Spectrum of Covariance Matrix')
    ax1.grid(True, alpha=0.3)
    
    # Add participation ratio line
    participation = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    ax1.axvline(x=participation, color='red', linestyle='--', 
                label=f'Participation Ratio: {participation:.1f}')
    ax1.legend()
    
    # 2. Cumulative variance explained
    cumvar = np.cumsum(eigenvals) / eigenvals.sum()
    ax2.plot(cumvar, '-', linewidth=2)
    ax2.axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90% variance')
    ax2.axhline(y=0.95, color='orange', linestyle='--', alpha=0.7, label='95% variance')
    ax2.axhline(y=0.99, color='green', linestyle='--', alpha=0.7, label='99% variance')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Variance Explained')
    ax2.set_title('Variance Explained by Principal Components')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distance distribution
    pdm = tree.phylogenetic_distance_matrix()
    taxa = list(tree.taxon_namespace)
    distances = []
    for i, t1 in enumerate(taxa):
        for j, t2 in enumerate(taxa):
            if i < j:
                distances.append(pdm.distance(t1, t2))
    
    ax3.hist(distances, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.set_xlabel('Pairwise Distance')
    ax3.set_ylabel('Count')
    ax3.set_title('Distribution of Pairwise Phylogenetic Distances')
    ax3.grid(True, alpha=0.3)
    
    # 4. Covariance matrix heatmap (subset for visibility)
    subset_size = min(50, cov_matrix.shape[0])
    im = ax4.imshow(cov_matrix[:subset_size, :subset_size], cmap='RdBu_r', aspect='auto')
    ax4.set_title(f'Covariance Matrix Heatmap (first {subset_size} species)')
    ax4.set_xlabel('Species Index')
    ax4.set_ylabel('Species Index')
    plt.colorbar(im, ax=ax4)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_diagnostics.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Diagnostic plots saved: {output_prefix}_diagnostics.png")

def main():
    print("🔬 Phylogenetic Tree and Covariance Matrix Analysis")
    print("=" * 60)
    
    # Analyze both trees
    trees_to_analyze = [
        ("Original tree", "covariance_matrix.txt", "species_names.txt"),
        ("New tree", "data/jun18_stag_tree.tre", None)
    ]
    
    for tree_name, tree_file, species_file in trees_to_analyze:
        print(f"\n\n{'='*60}")
        print(f"Analyzing: {tree_name}")
        print(f"{'='*60}")
        
        if tree_file.endswith('.txt') and species_file:
            # Load pre-computed matrix
            print(f"Loading pre-computed covariance matrix...")
            cov_matrix = np.loadtxt(tree_file)
            eigenvals = np.linalg.eigvals(cov_matrix)
            eigenvals = np.sort(eigenvals)[::-1]
            tree = None
            
            print(f"   Matrix shape: {cov_matrix.shape}")
            print(f"   Condition number: {np.linalg.cond(cov_matrix):.2e}")
            print(f"   Participation ratio: {(eigenvals.sum()**2)/(eigenvals**2).sum():.1f}")
        else:
            # Analyze tree directly
            tree, cov_matrix, eigenvals = analyze_tree_structure(tree_file)
            diagnose_tree_problems(tree, cov_matrix)
            
            # Create visualizations
            output_prefix = tree_file.replace('/', '_').replace('.', '_')
            create_visualization(tree, cov_matrix, eigenvals, output_prefix)
    
    # General recommendations
    suggest_improvements()
    
    print(f"\n\n🎯 Bottom Line:")
    print("=" * 60)
    print("""
The poor effective sample size is likely due to:

1. **Biological Reality**: Insects have massive radiations with many closely related species
2. **Sampling Bias**: Oversampling of certain clades (e.g., social insects)
3. **Tree Construction**: Single-gene trees may lack resolution for recent divergences
4. **Mathematical Inevitability**: High-dimensional covariance matrices are often ill-conditioned

The spectral regularization approach is the correct mathematical solution, but you could
also consider biological solutions like phylogenetic subsampling or higher taxonomic level
analyses (genus/family instead of species level).
""")

if __name__ == "__main__":
    main()