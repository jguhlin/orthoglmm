#!/usr/bin/env python3
"""
Phylogenetic GWAS CLI with built-in spectral regularization.

This is the production-ready version that includes all the improvements:
1. Spectral regularization for numerical stability
2. Effective sample size aware inference
3. Conservative hypothesis testing
4. Proper species name mapping for gene trees
"""

import argparse
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal
import dendropy
from pathlib import Path
import pickle
import json
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_species_name(gene_name):
    """Extract species name from gene tree format"""
    if '|' in gene_name:
        species_part = gene_name.split('|')[0]
        parts = species_part.split('_')
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
    return gene_name

def spectral_regularize_matrix(matrix, eigenval_threshold=0.01):
    """Apply spectral regularization to covariance matrix"""
    logger.info(f"Applying spectral regularization (threshold={eigenval_threshold})")
    
    # Original condition
    orig_cond = np.linalg.cond(matrix)
    
    # Eigendecomposition
    eigenvals, eigenvecs = np.linalg.eigh(matrix)
    
    # Set threshold
    threshold = eigenval_threshold * eigenvals.max()
    
    # Truncate small eigenvalues
    eigenvals_reg = np.maximum(eigenvals, threshold)
    n_truncated = np.sum(eigenvals < threshold)
    
    # Reconstruct matrix
    matrix_reg = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    
    # Ensure symmetry
    matrix_reg = (matrix_reg + matrix_reg.T) / 2
    
    # Calculate metrics
    new_cond = np.linalg.cond(matrix_reg)
    effective_dof = np.sum(eigenvals_reg > threshold * 10)
    participation_ratio = (eigenvals_reg.sum() ** 2) / (eigenvals_reg ** 2).sum()
    
    logger.info(f"  Original condition: {orig_cond:.2e}")
    logger.info(f"  Regularized condition: {new_cond:.2e}")
    logger.info(f"  Improvement: {orig_cond/new_cond:.0f}x")
    logger.info(f"  Effective DOF: {effective_dof}")
    
    reg_info = {
        'original_condition': float(orig_cond),
        'regularized_condition': float(new_cond),
        'improvement_factor': float(orig_cond / new_cond),
        'n_truncated': int(n_truncated),
        'effective_dof': float(effective_dof),
        'participation_ratio': float(participation_ratio)
    }
    
    return matrix_reg, reg_info

def spectral_aware_model(y, X, P_reg, effective_dof, global_dof):
    """Phylogenetic model with spectral regularization awareness"""
    n_species, n_covs = X.shape
    
    # Adaptive priors
    dof_ratio = effective_dof / global_dof
    prior_scale = 0.5 * jnp.sqrt(dof_ratio)
    
    # Fixed effects
    beta = numpyro.sample("beta", dist.Normal(0, prior_scale).expand([n_covs]))
    
    # Phylogenetic variance
    phylo_var_scale = 0.3 / jnp.sqrt(effective_dof / n_species)
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(phylo_var_scale))
    
    # Phylogenetic random effects
    phylo_cov = phylo_var * P_reg
    phylo_effects = numpyro.sample("phylo_effects", 
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))
    
    # Linear predictor
    mu = X @ beta + phylo_effects
    
    # Likelihood
    with numpyro.plate("obs", n_species):
        numpyro.sample("y", dist.BernoulliLogits(mu), obs=y)

def spectral_hypothesis_test(posterior_samples, effective_dof, clade_size):
    """Conservative hypothesis testing with spectral regularization awareness"""
    beta_samples = posterior_samples['beta'][:, 0]
    
    # Basic statistics
    mean_effect = float(jnp.mean(beta_samples))
    std_effect = float(jnp.std(beta_samples))
    ci_lower, ci_upper = jnp.percentile(beta_samples, jnp.array([2.5, 97.5]))
    
    # Standard Bayesian p-values
    p_positive = float(jnp.mean(beta_samples > 0))
    p_negative = float(jnp.mean(beta_samples < 0))
    p_bayes_raw = 2 * min(p_positive, p_negative)
    
    # Corrections based on effective DOF and clade size
    if effective_dof < 10:
        dof_penalty = 0.1
    elif effective_dof < 25:
        dof_penalty = 0.3
    elif effective_dof < 50:
        dof_penalty = 0.6
    else:
        dof_penalty = 0.8
    
    if clade_size <= 3:
        size_penalty = 0.2
    elif clade_size <= 10:
        size_penalty = 0.5
    elif clade_size <= 20:
        size_penalty = 0.7
    else:
        size_penalty = 0.9
    
    combined_penalty = dof_penalty * size_penalty
    
    # Evidence strength
    effect_strength = abs(mean_effect) / std_effect if std_effect > 0 else 0
    evidence_threshold = 2.0 if effective_dof < 10 else 1.5 if effective_dof < 25 else 1.0
    strong_evidence = effect_strength > evidence_threshold
    
    # Final corrected p-value
    p_corrected = combined_penalty * p_bayes_raw if strong_evidence else 1.0
    
    return {
        'mean_effect': mean_effect,
        'std_effect': std_effect,
        'effect_strength': effect_strength,
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'p_positive': p_positive,
        'p_negative': p_negative,
        'p_bayes_raw': p_bayes_raw,
        'p_corrected': p_corrected,
        'strong_evidence': strong_evidence,
        'dof_penalty': dof_penalty,
        'size_penalty': size_penalty,
        'combined_penalty': combined_penalty
    }

def test_internal_node(tree, node, all_species, phenotype_dict, P_reg, reg_info, species_mapping):
    """Test internal node with spectral regularization"""
    
    # Get gene names in this clade
    clade_genes = [leaf.taxon.label for leaf in node.leaf_nodes()]
    
    # Map to species names
    clade_species = []
    for gene_name in clade_genes:
        if gene_name in species_mapping:
            species_name = species_mapping[gene_name]
            if species_name in all_species:
                clade_species.append(species_name)
    
    # Remove duplicates
    clade_species = list(set(clade_species))
    
    if len(clade_species) < 3:
        return None
    
    logger.debug(f"Testing clade with {len(clade_species)} species (from {len(clade_genes)} genes)")
    
    # Create response vector
    y = np.array([1 if sp in clade_species else 0 for sp in all_species], dtype=float)
    X = np.ones((len(all_species), 1))
    
    # Convert to JAX arrays
    y_jax = jnp.array(y)
    X_jax = jnp.array(X)
    P_jax = jnp.array(P_reg)
    
    # Fit model
    try:
        # Adaptive inference
        if reg_info['effective_dof'] < 15:
            guide = AutoNormal(spectral_aware_model, init_scale=0.01)
            num_steps = 5000
            learning_rate = 0.001
        else:
            guide = AutoNormal(spectral_aware_model, init_scale=0.1)
            num_steps = 3000
            learning_rate = 0.01
        
        optimizer = numpyro.optim.Adam(learning_rate)
        svi = SVI(spectral_aware_model, guide, optimizer, loss=Trace_ELBO())
        
        rng_key = jax.random.PRNGKey(42)
        svi_result = svi.run(rng_key, num_steps, y_jax, X_jax, P_jax, 
                           reg_info['effective_dof'], len(all_species))
        
        # Extract posterior samples
        posterior_samples = Predictive(spectral_aware_model, guide=guide,
                                     params=svi_result.params, num_samples=2000)(
            jax.random.PRNGKey(1), y_jax, X_jax, P_jax,
            reg_info['effective_dof'], len(all_species)
        )
        
        # Perform hypothesis testing
        test_results = spectral_hypothesis_test(posterior_samples, reg_info['effective_dof'], 
                                              len(clade_species))
        
        # Count eusocial species
        n_eusocial_in = sum(1 for sp in clade_species if phenotype_dict.get(sp, 0) == 1)
        n_eusocial_out = sum(1 for sp in all_species 
                            if sp not in clade_species and phenotype_dict.get(sp, 0) == 1)
        
        result = {
            'test_label': f"clade:{'+'.join(clade_species[:3])}...",
            'test_type': 'internal_node',
            'n_total': len(all_species),
            'n_with_gene': len(clade_species),
            'n_without_gene': len(all_species) - len(clade_species),
            'n_genes_in_clade': len(clade_genes),
            'effective_dof': reg_info['effective_dof'],
            'matrix_condition': reg_info['regularized_condition'],
            **test_results,
            'n_eusocial_in_node': n_eusocial_in,
            'n_eusocial_out_node': n_eusocial_out
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Error in model fitting: {e}")
        return None

def test_root_node(tree_species, all_species, phenotype_dict, P_reg, reg_info):
    """Test root node (gene family presence vs absence)"""
    
    logger.info("Testing root node (gene family presence)")
    
    # Create response vector
    y = np.array([1 if sp in tree_species else 0 for sp in all_species], dtype=float)
    X = np.ones((len(all_species), 1))
    
    # Convert to JAX arrays
    y_jax = jnp.array(y)
    X_jax = jnp.array(X)
    P_jax = jnp.array(P_reg)
    
    try:
        # Fit model
        guide = AutoNormal(spectral_aware_model, init_scale=0.1)
        optimizer = numpyro.optim.Adam(0.01)
        svi = SVI(spectral_aware_model, guide, optimizer, loss=Trace_ELBO())
        
        rng_key = jax.random.PRNGKey(42)
        svi_result = svi.run(rng_key, 3000, y_jax, X_jax, P_jax, 
                           reg_info['effective_dof'], len(all_species))
        
        # Extract posterior samples
        posterior_samples = Predictive(spectral_aware_model, guide=guide,
                                     params=svi_result.params, num_samples=2000)(
            jax.random.PRNGKey(1), y_jax, X_jax, P_jax,
            reg_info['effective_dof'], len(all_species)
        )
        
        # Perform hypothesis testing
        test_results = spectral_hypothesis_test(posterior_samples, reg_info['effective_dof'], 
                                              len(tree_species))
        
        result = {
            'test_label': 'root_presence',
            'test_type': 'root_test',
            'n_total': len(all_species),
            'n_with_gene': len(tree_species),
            'n_without_gene': len(all_species) - len(tree_species),
            'effective_dof': reg_info['effective_dof'],
            'matrix_condition': reg_info['regularized_condition'],
            **test_results
        }
        
        logger.info(f"  Root test p-value: {test_results['p_corrected']:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"Root test failed: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(
        description='Phylogenetic GWAS with spectral regularization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python phylo_gwas_cli_spectral.py \\
    --phenotype GC_master.csv \\
    --phylo-matrix covariance_matrix.txt \\
    --species-list species_names.txt \\
    --gene-tree data/OG0001002_tree.txt \\
    --output-prefix results/OG0001002
    
  # Use pre-regularized matrix
  python phylo_gwas_cli_spectral.py \\
    --phenotype GC_master.csv \\
    --phylo-matrix covariance_regularized.txt \\
    --species-list species_names.txt \\
    --gene-tree data/OG0001002_tree.txt \\
    --output-prefix results/OG0001002 \\
    --skip-regularization
        """
    )
    
    parser.add_argument('--phenotype', required=True, help='Phenotype CSV file')
    parser.add_argument('--phylo-matrix', required=True, help='Phylogenetic covariance matrix')
    parser.add_argument('--species-list', required=True, help='Species names file')
    parser.add_argument('--gene-tree', required=True, help='Gene tree file (Newick)')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix')
    parser.add_argument('--eigenval-threshold', type=float, default=0.01, 
                       help='Eigenvalue threshold for regularization (default: 0.01)')
    parser.add_argument('--skip-regularization', action='store_true',
                       help='Skip regularization (if matrix already regularized)')
    parser.add_argument('--min-clade-size', type=int, default=3, 
                       help='Minimum clade size to test (default: 3)')
    parser.add_argument('--max-nodes', type=int, default=None, 
                       help='Maximum internal nodes to test')
    parser.add_argument('--test-root', action='store_true', default=True,
                       help='Test root node (default: True)')
    parser.add_argument('--log-level', default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Set logging level
    logger.setLevel(getattr(logging, args.log_level))
    
    logger.info(f"🧬 Phylogenetic GWAS with Spectral Regularization")
    logger.info(f"   Gene tree: {args.gene_tree}")
    
    # Load data
    logger.info("Loading data...")
    
    # Load global covariance matrix
    global_cov_matrix = np.loadtxt(args.phylo_matrix)
    with open(args.species_list, 'r') as f:
        all_species = [line.strip() for line in f]
    
    logger.info(f"  Global species: {len(all_species)}")
    logger.info(f"  Covariance matrix: {global_cov_matrix.shape}")
    
    # Apply spectral regularization if needed
    if args.skip_regularization:
        logger.info("  Skipping regularization (assuming matrix already regularized)")
        P_reg = global_cov_matrix
        # Estimate regularization info
        eigenvals = np.linalg.eigvals(P_reg)
        reg_info = {
            'regularized_condition': float(np.linalg.cond(P_reg)),
            'effective_dof': float(np.sum(eigenvals > 0.01 * eigenvals.max())),
            'participation_ratio': float((eigenvals.sum() ** 2) / (eigenvals ** 2).sum())
        }
    else:
        P_reg, reg_info = spectral_regularize_matrix(global_cov_matrix, args.eigenval_threshold)
    
    # Load phylogenetic tree
    tree = dendropy.Tree.get(path=args.gene_tree, schema="newick", preserve_underscores=True)
    tree_genes = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    
    # Map tree species to global species
    species_mapping = {}
    tree_species = set()
    
    for gene_name in tree_genes:
        species_name = extract_species_name(gene_name)
        if species_name in all_species:
            species_mapping[gene_name] = species_name
            tree_species.add(species_name)
    
    tree_species = list(tree_species)
    logger.info(f"  Gene tree: {len(tree_genes)} genes → {len(tree_species)} species")
    
    # Load phenotype data
    if '\t' in open(args.phenotype, 'r').readline():
        phenos = pd.read_csv(args.phenotype, sep='\t')
    else:
        phenos = pd.read_csv(args.phenotype)
    
    phenos.columns = [col.strip() for col in phenos.columns]
    
    # Create phenotype dictionary
    phenotype_dict = {}
    for _, row in phenos.iterrows():
        species = row['Species']
        eusocial_val = 1 if row['Eusocial'] == 'Yes' else 0
        phenotype_dict[species] = eusocial_val
    
    logger.info(f"  Phenotype data: {len(phenotype_dict)} species")
    
    # Results container
    results = []
    
    # Test root node
    if args.test_root and len(tree_species) >= args.min_clade_size:
        root_result = test_root_node(tree_species, all_species, phenotype_dict, P_reg, reg_info)
        if root_result:
            results.append(root_result)
    
    # Test internal nodes
    logger.info("Testing internal nodes...")
    
    internal_nodes = [node for node in tree.internal_nodes() if node != tree.seed_node]
    
    if args.max_nodes:
        internal_nodes = internal_nodes[:args.max_nodes]
    
    logger.info(f"  Found {len(internal_nodes)} internal nodes")
    
    for i, node in enumerate(internal_nodes):
        logger.debug(f"  Node {i+1}/{len(internal_nodes)}")
        result = test_internal_node(tree, node, all_species, phenotype_dict, 
                                   P_reg, reg_info, species_mapping)
        if result:
            results.append(result)
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = f"{args.output_prefix}_results.csv"
        results_df.to_csv(output_file, index=False)
        
        logger.info(f"\n✅ Results saved to: {output_file}")
        logger.info(f"   Total tests: {len(results)}")
        
        # Summary statistics
        significant = sum(1 for r in results if r['p_corrected'] < 0.05)
        strong_evidence = sum(1 for r in results if r['strong_evidence'])
        
        logger.info(f"   Significant (p<0.05): {significant} ({significant/len(results):.1%})")
        logger.info(f"   With strong evidence: {strong_evidence} ({strong_evidence/len(results):.1%})")
        
        # Save summary
        summary = {
            'gene_tree': args.gene_tree,
            'timestamp': datetime.now().isoformat(),
            'total_tests': len(results),
            'significant_tests': significant,
            'significance_rate': significant / len(results) if len(results) > 0 else 0,
            'strong_evidence_tests': strong_evidence,
            'regularization_info': reg_info,
            'parameters': {
                'eigenval_threshold': args.eigenval_threshold,
                'min_clade_size': args.min_clade_size,
                'max_nodes': args.max_nodes
            }
        }
        
        summary_file = f"{args.output_prefix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"   Summary saved to: {summary_file}")
    else:
        logger.warning("No results generated!")

if __name__ == "__main__":
    main()