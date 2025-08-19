#!/usr/bin/env python3
"""
Practical solutions to improve phylogenetic analysis by addressing
the biological and methodological issues identified.
"""

import numpy as np
import pandas as pd
import dendropy
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def phylogenetic_subsampling(tree_file, output_tree=None, strategy='representative', 
                           min_distance=0.01, max_per_genus=5):
    """
    Reduce phylogenetic redundancy through intelligent subsampling
    
    Strategies:
    - 'representative': Keep one representative per closely related cluster
    - 'genus_limit': Limit number of species per genus
    - 'distance_filter': Remove species closer than min_distance
    """
    print(f"🌿 Phylogenetic Subsampling (strategy: {strategy})")
    
    # Load tree
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    original_species = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    
    print(f"   Original species: {len(original_species)}")
    
    if strategy == 'representative':
        # Cluster based on phylogenetic distance
        pdm = tree.phylogenetic_distance_matrix()
        taxa = list(tree.taxon_namespace)
        
        # Build distance matrix
        n = len(taxa)
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                dist_matrix[i, j] = pdm.distance(taxa[i], taxa[j])
        
        # Hierarchical clustering
        condensed_dist = squareform(dist_matrix)
        linkage_matrix = linkage(condensed_dist, method='average')
        clusters = fcluster(linkage_matrix, t=min_distance, criterion='distance')
        
        # Select representative from each cluster
        selected_indices = []
        for cluster_id in np.unique(clusters):
            cluster_members = np.where(clusters == cluster_id)[0]
            
            if len(cluster_members) == 1:
                selected_indices.append(cluster_members[0])
            else:
                # Select the most "central" species in the cluster
                cluster_distances = dist_matrix[np.ix_(cluster_members, cluster_members)]
                centrality = cluster_distances.sum(axis=1)
                most_central = cluster_members[np.argmin(centrality)]
                selected_indices.append(most_central)
        
        selected_species = [taxa[i].label for i in selected_indices]
        
    elif strategy == 'genus_limit':
        # Limit species per genus
        genus_counts = defaultdict(list)
        
        for species in original_species:
            if '_' in species:
                genus = species.split('_')[0]
                genus_counts[genus].append(species)
        
        selected_species = []
        for genus, species_list in genus_counts.items():
            if len(species_list) <= max_per_genus:
                selected_species.extend(species_list)
            else:
                # Keep first max_per_genus species (could be randomized)
                selected_species.extend(species_list[:max_per_genus])
                
    elif strategy == 'distance_filter':
        # Remove species that are too close to others
        pdm = tree.phylogenetic_distance_matrix()
        taxa = list(tree.taxon_namespace)
        
        selected_indices = list(range(len(taxa)))
        
        # Greedy removal of close species
        for i in range(len(taxa)):
            if i not in selected_indices:
                continue
            for j in range(i + 1, len(taxa)):
                if j not in selected_indices:
                    continue
                if pdm.distance(taxa[i], taxa[j]) < min_distance:
                    selected_indices.remove(j)
        
        selected_species = [taxa[i].label for i in selected_indices]
    
    print(f"   Selected species: {len(selected_species)}")
    print(f"   Reduction: {len(original_species) - len(selected_species)} species removed")
    print(f"   Retention rate: {len(selected_species)/len(original_species)*100:.1f}%")
    
    # Create pruned tree
    taxa_to_remove = set(original_species) - set(selected_species)
    pruned_tree = tree.extract_tree_without_taxa_labels(taxa_to_remove)
    
    if output_tree:
        pruned_tree.write(path=output_tree, schema="newick")
        print(f"   Pruned tree saved: {output_tree}")
    
    return pruned_tree, selected_species

def apply_pagel_lambda_transformation(cov_matrix, lambda_param=0.5):
    """
    Apply Pagel's lambda transformation to reduce phylogenetic signal
    
    Lambda = 0: No phylogenetic correlation (star phylogeny)
    Lambda = 1: Full phylogenetic correlation (original tree)
    """
    print(f"🔧 Applying Pagel's Lambda Transformation (λ = {lambda_param})")
    
    # Lambda transformation: multiply off-diagonal elements by lambda
    n = cov_matrix.shape[0]
    lambda_matrix = lambda_param * np.ones((n, n))
    np.fill_diagonal(lambda_matrix, 1.0)  # Keep diagonal unchanged
    
    transformed_cov = cov_matrix * lambda_matrix
    
    # Ensure positive definiteness
    eigenvals, eigenvecs = np.linalg.eigh(transformed_cov)
    eigenvals = np.maximum(eigenvals, 1e-8)
    transformed_cov = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    print(f"   Original condition number: {np.linalg.cond(cov_matrix):.2e}")
    print(f"   Transformed condition number: {np.linalg.cond(transformed_cov):.2e}")
    
    # Calculate effective sample size
    eigenvals_trans = np.linalg.eigvals(transformed_cov)
    participation_ratio = (eigenvals_trans.sum() ** 2) / (eigenvals_trans ** 2).sum()
    print(f"   Effective DOF (participation ratio): {participation_ratio:.1f}")
    
    return transformed_cov

def ornstein_uhlenbeck_transformation(cov_matrix, alpha=1.0):
    """
    Apply Ornstein-Uhlenbeck transformation for bounded evolution
    
    OU model: traits evolve toward an optimum with strength α
    """
    print(f"🌊 Applying Ornstein-Uhlenbeck Transformation (α = {alpha})")
    
    # OU covariance: C_OU = σ²/(2α) * (1 - exp(-2α*t)) * exp(-α*|s-t|)
    # Simplified: scale by exponential decay
    
    # Get distance matrix (approximate from covariance)
    # For Brownian motion: C_ij = shared branch length
    n = cov_matrix.shape[0]
    
    # Apply OU scaling
    ou_matrix = np.zeros_like(cov_matrix)
    
    for i in range(n):
        for j in range(n):
            if i == j:
                # Variance under OU
                ou_matrix[i, j] = cov_matrix[i, j] * (1 - np.exp(-2 * alpha * cov_matrix[i, j]))
            else:
                # Covariance with OU decay
                distance_proxy = cov_matrix[i, i] + cov_matrix[j, j] - 2 * cov_matrix[i, j]
                ou_matrix[i, j] = cov_matrix[i, j] * np.exp(-alpha * distance_proxy)
    
    # Ensure positive definiteness
    eigenvals, eigenvecs = np.linalg.eigh(ou_matrix)
    eigenvals = np.maximum(eigenvals, 1e-8)
    ou_matrix = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    print(f"   Original condition number: {np.linalg.cond(cov_matrix):.2e}")
    print(f"   OU transformed condition number: {np.linalg.cond(ou_matrix):.2e}")
    
    # Calculate effective sample size
    eigenvals_ou = np.linalg.eigvals(ou_matrix)
    participation_ratio = (eigenvals_ou.sum() ** 2) / (eigenvals_ou ** 2).sum()
    print(f"   Effective DOF (participation ratio): {participation_ratio:.1f}")
    
    return ou_matrix

def taxonomic_level_analysis(tree_file, level='genus'):
    """
    Analyze at genus or family level instead of species level
    """
    print(f"🏷️  Taxonomic Level Analysis (level: {level})")
    
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    species = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    
    # Group by taxonomic level
    taxon_groups = defaultdict(list)
    
    for sp in species:
        if '_' in sp:
            parts = sp.split('_')
            if level == 'genus':
                taxon = parts[0]
            elif level == 'family':
                # Would need taxonomy database; approximate by first letter
                taxon = parts[0][0]  # Very crude approximation
            else:
                taxon = sp
        else:
            taxon = sp
        
        taxon_groups[taxon].append(sp)
    
    print(f"   Original species: {len(species)}")
    print(f"   {level.capitalize()} groups: {len(taxon_groups)}")
    print(f"   Reduction factor: {len(species)/len(taxon_groups):.1f}x")
    
    # For each group, select representative species
    representatives = []
    for taxon, group_species in taxon_groups.items():
        # Select first species as representative (could be improved)
        representatives.append(group_species[0])
    
    print(f"   Representative species selected: {len(representatives)}")
    
    return representatives, taxon_groups

def branch_length_transformations(cov_matrix, transformation='sqrt'):
    """
    Apply branch length transformations to improve conditioning
    """
    print(f"📐 Branch Length Transformation: {transformation}")
    
    if transformation == 'sqrt':
        # Square root transformation
        transformed = np.sqrt(np.abs(cov_matrix))
        # Restore covariance properties
        transformed = transformed @ transformed.T
    elif transformation == 'log':
        # Log transformation (add small constant to avoid log(0))
        transformed = np.log(cov_matrix + 1e-6)
    elif transformation == 'power':
        # Power transformation (β < 1 reduces long branches)
        beta = 0.5
        transformed = np.power(cov_matrix, beta)
    else:
        transformed = cov_matrix
    
    # Ensure positive definiteness
    eigenvals, eigenvecs = np.linalg.eigh(transformed)
    eigenvals = np.maximum(eigenvals, 1e-8)
    transformed = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    print(f"   Original condition number: {np.linalg.cond(cov_matrix):.2e}")
    print(f"   Transformed condition number: {np.linalg.cond(transformed):.2e}")
    
    return transformed

def comprehensive_improvement_pipeline(tree_file, cov_matrix_file, output_prefix):
    """
    Apply multiple improvement strategies and compare results
    """
    print("🔧 Comprehensive Phylogenetic Improvement Pipeline")
    print("=" * 60)
    
    # Load original data
    if cov_matrix_file.endswith('.txt'):
        original_cov = np.loadtxt(cov_matrix_file)
        print(f"Original matrix: {original_cov.shape}, condition = {np.linalg.cond(original_cov):.2e}")
    
    strategies = {}
    
    # 1. Spectral regularization (baseline)
    eigenvals, eigenvecs = np.linalg.eigh(original_cov)
    threshold = 0.01 * eigenvals.max()
    eigenvals_reg = np.maximum(eigenvals, threshold)
    spectral_cov = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    strategies['spectral_regularization'] = spectral_cov
    
    # 2. Pagel's lambda transformation
    lambda_cov = apply_pagel_lambda_transformation(original_cov, lambda_param=0.3)
    strategies['pagel_lambda_0.3'] = lambda_cov
    
    # 3. OU transformation
    ou_cov = ornstein_uhlenbeck_transformation(original_cov, alpha=0.5)
    strategies['ornstein_uhlenbeck'] = ou_cov
    
    # 4. Branch length transformation
    sqrt_cov = branch_length_transformations(original_cov, 'sqrt')
    strategies['sqrt_transform'] = sqrt_cov
    
    # 5. Combined approach
    combined_cov = apply_pagel_lambda_transformation(spectral_cov, lambda_param=0.5)
    strategies['combined_spectral_lambda'] = combined_cov
    
    # Compare all strategies
    results = []
    
    for name, cov_matrix in strategies.items():
        condition_num = np.linalg.cond(cov_matrix)
        eigenvals = np.linalg.eigvals(cov_matrix)
        participation = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
        
        result = {
            'strategy': name,
            'condition_number': condition_num,
            'effective_dof': participation,
            'improvement_vs_original': np.linalg.cond(original_cov) / condition_num
        }
        results.append(result)
        
        # Save matrix
        output_file = f"{output_prefix}_{name}_cov_matrix.txt"
        np.savetxt(output_file, cov_matrix, fmt='%.10f')
    
    # Create comparison table
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('effective_dof', ascending=False)
    
    print(f"\n📊 Strategy Comparison:")
    print(results_df.to_string(index=False, float_format='%.2e'))
    
    # Save comparison
    results_df.to_csv(f"{output_prefix}_strategy_comparison.csv", index=False)
    
    # Visualize comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Condition numbers
    ax1.bar(range(len(results)), [r['condition_number'] for r in results])
    ax1.set_yscale('log')
    ax1.set_xticks(range(len(results)))
    ax1.set_xticklabels([r['strategy'] for r in results], rotation=45, ha='right')
    ax1.set_ylabel('Condition Number (log scale)')
    ax1.set_title('Condition Number by Strategy')
    ax1.grid(True, alpha=0.3)
    
    # Effective DOF
    ax2.bar(range(len(results)), [r['effective_dof'] for r in results])
    ax2.set_xticks(range(len(results)))
    ax2.set_xticklabels([r['strategy'] for r in results], rotation=45, ha='right')
    ax2.set_ylabel('Effective Degrees of Freedom')
    ax2.set_title('Statistical Power by Strategy')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_strategy_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Comparison plot saved: {output_prefix}_strategy_comparison.png")
    
    return results_df

def main():
    print("🔬 Phylogenetic Analysis Improvement Toolkit")
    print("=" * 60)
    
    # Test different approaches
    tree_file = "data/jun18_stag_tree.tre"
    cov_matrix_file = "covariance_matrix.txt"  # Original matrix
    
    print(f"\n1. Subsampling Analysis:")
    if Path(tree_file).exists():
        pruned_tree, selected_species = phylogenetic_subsampling(
            tree_file, 
            output_tree="subsampled_tree.tre",
            strategy='representative',
            min_distance=0.05
        )
    
    print(f"\n2. Taxonomic Level Analysis:")
    if Path(tree_file).exists():
        genus_reps, genus_groups = taxonomic_level_analysis(tree_file, level='genus')
    
    print(f"\n3. Comprehensive Matrix Improvement:")
    if Path(cov_matrix_file).exists():
        comparison_df = comprehensive_improvement_pipeline(
            tree_file, 
            cov_matrix_file, 
            "improved_matrices"
        )
        
        print(f"\n🏆 Recommended Approach:")
        best_strategy = comparison_df.loc[comparison_df['effective_dof'].idxmax()]
        print(f"   Best strategy: {best_strategy['strategy']}")
        print(f"   Effective DOF: {best_strategy['effective_dof']:.1f}")
        print(f"   Condition improvement: {best_strategy['improvement_vs_original']:.0f}x")

if __name__ == "__main__":
    from pathlib import Path
    main()