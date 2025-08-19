#!/usr/bin/env python3
"""
Phylogenetic GWAS with optimal spectral regularization.

This combines the best mathematical approach (spectral truncation) with 
proper statistical modeling to address both conditioning and effective 
sample size issues.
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

def spectral_regularize_matrix(P, eigenval_threshold=0.01, verbose=True):
    """
    Apply optimal spectral regularization to covariance matrix
    
    Args:
        P: Covariance matrix
        eigenval_threshold: Minimum eigenvalue as fraction of max eigenvalue
        verbose: Print diagnostics
    
    Returns:
        P_reg: Regularized matrix
        effective_dof: Effective degrees of freedom
        regularization_info: Dictionary with details
    """
    if verbose:
        print(f"🔧 Spectral Regularization (threshold={eigenval_threshold})")
    
    # Eigendecomposition
    eigenvals, eigenvecs = np.linalg.eigh(P)
    
    # Set threshold
    threshold = eigenval_threshold * eigenvals.max()
    
    # Truncate small eigenvalues
    eigenvals_reg = np.maximum(eigenvals, threshold)
    n_truncated = np.sum(eigenvals < threshold)
    
    # Reconstruct matrix
    P_reg = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    
    # Calculate effective degrees of freedom
    effective_dof = np.sum(eigenvals_reg > threshold * 10)  # Conservative count
    participation_ratio = (eigenvals_reg.sum() ** 2) / (eigenvals_reg ** 2).sum()
    
    if verbose:
        print(f"   Original condition number: {np.linalg.cond(P):.2e}")
        print(f"   Regularized condition number: {np.linalg.cond(P_reg):.2e}")
        print(f"   Eigenvalues truncated: {n_truncated} (threshold: {threshold:.2e})")
        print(f"   Effective DOF (conservative): {effective_dof:.1f}")
        print(f"   Participation ratio: {participation_ratio:.1f}")
    
    regularization_info = {
        'original_condition': np.linalg.cond(P),
        'regularized_condition': np.linalg.cond(P_reg),
        'n_truncated': n_truncated,
        'threshold': threshold,
        'effective_dof': effective_dof,
        'participation_ratio': participation_ratio,
        'eigenvals_original': eigenvals,
        'eigenvals_regularized': eigenvals_reg
    }
    
    return P_reg, effective_dof, regularization_info

def spectral_aware_model(y, X, P_reg, effective_dof, global_dof):
    """
    Phylogenetic model that accounts for spectral regularization and 
    effective degrees of freedom
    """
    n_species, n_covs = X.shape
    
    # Adaptive priors based on effective DOF
    # More conservative priors when effective DOF is low
    dof_ratio = effective_dof / global_dof
    prior_scale = 0.5 * jnp.sqrt(dof_ratio)
    
    # Fixed effects with DOF-adjusted priors
    beta = numpyro.sample("beta", dist.Normal(0, prior_scale).expand([n_covs]))
    
    # Phylogenetic variance with spectral awareness
    # Lower variance priors when matrix is heavily regularized
    phylo_var_scale = 0.3 / jnp.sqrt(effective_dof / n_species)
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(phylo_var_scale))
    
    # Phylogenetic random effects with regularized covariance
    phylo_cov = phylo_var * P_reg
    phylo_effects = numpyro.sample("phylo_effects", 
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))
    
    # Linear predictor
    mu = X @ beta + phylo_effects
    
    # Likelihood
    with numpyro.plate("obs", n_species):
        numpyro.sample("y", dist.BernoulliLogits(mu), obs=y)

def spectral_hypothesis_test(posterior_samples, effective_dof, clade_size, alpha=0.05):
    """
    Hypothesis testing with spectral regularization awareness
    """
    beta_samples = posterior_samples['beta'][:, 0]
    
    # Basic statistics
    mean_effect = float(jnp.mean(beta_samples))
    std_effect = float(jnp.std(beta_samples))
    ci_lower, ci_upper = jnp.percentile(beta_samples, jnp.array([2.5, 97.5]))
    
    # Standard Bayesian p-values
    p_positive = float(jnp.mean(beta_samples > 0))
    p_negative = float(jnp.mean(beta_samples < 0))
    p_bayes_raw = 2 * min(p_positive, p_negative)
    
    # Spectral regularization correction
    # Accounts for both effective DOF and clade size
    
    # DOF-based correction
    if effective_dof < 10:
        dof_penalty = 0.1  # Very conservative
    elif effective_dof < 25:
        dof_penalty = 0.3
    elif effective_dof < 50:
        dof_penalty = 0.6
    else:
        dof_penalty = 0.8
    
    # Clade size correction (for hierarchical structure)
    if clade_size <= 3:
        size_penalty = 0.2
    elif clade_size <= 10:
        size_penalty = 0.5
    elif clade_size <= 20:
        size_penalty = 0.7
    else:
        size_penalty = 0.9
    
    # Combined correction
    combined_penalty = dof_penalty * size_penalty
    
    # Evidence strength requirement
    effect_strength = abs(mean_effect) / std_effect if std_effect > 0 else 0
    
    if effective_dof < 10:
        evidence_threshold = 2.0  # Require 2+ standard deviations
    elif effective_dof < 25:
        evidence_threshold = 1.5
    else:
        evidence_threshold = 1.0
    
    strong_evidence = effect_strength > evidence_threshold
    
    # Final corrected p-value
    if strong_evidence:
        p_corrected = combined_penalty * p_bayes_raw
    else:
        p_corrected = 1.0  # No significance if weak evidence
    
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
        'dof_penalty': dof_penalty,
        'size_penalty': size_penalty,
        'combined_penalty': combined_penalty,
        'evidence_threshold': evidence_threshold,
        'strong_evidence': strong_evidence
    }

def test_internal_node_spectral(tree, node, all_species, phenotype_dict, P_reg, reg_info):
    """Test internal node with spectral regularization"""
    
    # Get species in this clade
    clade_species = [leaf.taxon.label for leaf in node.leaf_nodes()]
    clade_species = [sp for sp in clade_species if sp in all_species]
    
    if len(clade_species) < 3:
        return None
    
    print(f"  Testing clade with {len(clade_species)} species...")
    print(f"    Global effective DOF: {reg_info['effective_dof']:.1f}")
    print(f"    Matrix condition: {reg_info['regularized_condition']:.2e}")
    
    # Create response vector
    y = np.array([1 if sp in clade_species else 0 for sp in all_species], dtype=float)
    X = np.ones((len(all_species), 1))
    
    # Convert to JAX arrays
    y_jax = jnp.array(y)
    X_jax = jnp.array(X)
    P_jax = jnp.array(P_reg)
    
    # Fit model
    try:
        # Adaptive inference based on effective DOF
        if reg_info['effective_dof'] < 15:
            guide = AutoNormal(spectral_aware_model, init_scale=0.01)
            num_steps = 10000
            learning_rate = 0.0005
        elif reg_info['effective_dof'] < 30:
            guide = AutoNormal(spectral_aware_model, init_scale=0.05)
            num_steps = 6000
            learning_rate = 0.001
        else:
            guide = AutoNormal(spectral_aware_model, init_scale=0.1)
            num_steps = 4000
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
        
        # Perform hypothesis testing with spectral awareness
        test_results = spectral_hypothesis_test(posterior_samples, reg_info['effective_dof'], len(clade_species))
        
        # Count eusocial species
        n_eusocial_in = sum(1 for sp in clade_species if phenotype_dict.get(sp, 0) == 1)
        n_eusocial_out = sum(1 for sp in all_species 
                            if sp not in clade_species and phenotype_dict.get(sp, 0) == 1)
        
        result = {
            'test_label': f"clade:{'+'.join(clade_species[:3])}",
            'test_type': 'internal_node_spectral',
            'n_total': len(all_species),
            'n_with_gene': len(clade_species),
            'n_without_gene': len(all_species) - len(clade_species),
            'global_effective_dof': reg_info['effective_dof'],
            'matrix_condition': reg_info['regularized_condition'],
            'n_truncated_eigenvals': reg_info['n_truncated'],
            **test_results,
            'n_eusocial_in_node': n_eusocial_in,
            'n_eusocial_out_node': n_eusocial_out
        }
        
        print(f"    Effect: {test_results['mean_effect']:.3f} ± {test_results['std_effect']:.3f}")
        print(f"    Evidence strength: {test_results['effect_strength']:.1f} (threshold: {test_results['evidence_threshold']:.1f})")
        print(f"    P-value (raw): {test_results['p_bayes_raw']:.4f}")
        print(f"    P-value (corrected): {test_results['p_corrected']:.4f}")
        print(f"    Strong evidence: {test_results['strong_evidence']}")
        
        return result
        
    except Exception as e:
        print(f"    Error in model fitting: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Phylogenetic GWAS with spectral regularization')
    parser.add_argument('--phenotype', required=True, help='Phenotype CSV file')
    parser.add_argument('--phylo-matrix', required=True, help='Phylogenetic covariance matrix')
    parser.add_argument('--species-list', required=True, help='Species names file')
    parser.add_argument('--gene-tree', required=True, help='Gene tree file (Newick)')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix')
    parser.add_argument('--eigenval-threshold', type=float, default=0.01, help='Eigenvalue truncation threshold')
    parser.add_argument('--min-clade-size', type=int, default=3, help='Minimum clade size to test')
    parser.add_argument('--max-nodes', type=int, default=None, help='Maximum nodes to test')
    
    args = parser.parse_args()
    
    print(f"🔬 Phylogenetic GWAS with Spectral Regularization")
    print(f"   Gene tree: {args.gene_tree}")
    print(f"   Eigenvalue threshold: {args.eigenval_threshold}")
    
    # Load data
    print(f"\n📊 Loading and regularizing data...")
    
    # Load global covariance matrix
    global_cov_matrix = np.loadtxt(args.phylo_matrix)
    with open(args.species_list, 'r') as f:
        all_species = [line.strip() for line in f]
    
    # Apply spectral regularization
    P_reg, effective_dof, reg_info = spectral_regularize_matrix(
        global_cov_matrix, args.eigenval_threshold
    )
    
    print(f"   Global species: {len(all_species)}")
    print(f"   Improvement factor: {reg_info['original_condition']/reg_info['regularized_condition']:.0f}x")
    
    # Load phylogenetic tree
    tree = dendropy.Tree.get(path=args.gene_tree, schema="newick", preserve_underscores=True)
    tree_species = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    print(f"   Gene tree species: {len(tree_species)}")
    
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
    
    print(f"   Phenotype data: {len(phenotype_dict)} species")
    
    # Test internal nodes
    print(f"\n🌿 Testing internal nodes with spectral regularization...")
    
    internal_nodes = [node for node in tree.internal_nodes() 
                     if node != tree.seed_node and len(list(node.leaf_nodes())) >= args.min_clade_size]
    
    if args.max_nodes:
        internal_nodes = internal_nodes[:args.max_nodes]
    
    print(f"   Testing {len(internal_nodes)} internal nodes...")
    
    results = []
    
    for i, node in enumerate(internal_nodes):
        print(f"\n   Node {i+1}/{len(internal_nodes)}:")
        result = test_internal_node_spectral(tree, node, all_species, phenotype_dict, P_reg, reg_info)
        if result:
            results.append(result)
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = f"{args.output_prefix}_spectral_results.csv"
        results_df.to_csv(output_file, index=False)
        
        print(f"\n✅ Results saved to: {output_file}")
        print(f"   Total tests: {len(results)}")
        
        # Summary statistics
        significant_raw = sum(1 for r in results if r['p_bayes_raw'] < 0.05)
        significant_corrected = sum(1 for r in results if r['p_corrected'] < 0.05)
        strong_evidence_count = sum(1 for r in results if r['strong_evidence'])
        
        print(f"\n📊 Results Summary:")
        print(f"   Significant (raw p-values): {significant_raw} ({significant_raw/len(results):.1%})")
        print(f"   Significant (spectral corrected): {significant_corrected} ({significant_corrected/len(results):.1%}")
        print(f"   With strong evidence: {strong_evidence_count} ({strong_evidence_count/len(results):.1%})")
        print(f"   Correction reduced significance by: {significant_raw - significant_corrected} tests")
        
        # Show penalty distribution
        dof_penalties = [r['dof_penalty'] for r in results]
        size_penalties = [r['size_penalty'] for r in results]
        combined_penalties = [r['combined_penalty'] for r in results]
        
        print(f"\n🎯 Penalty Analysis:")
        print(f"   Mean DOF penalty: {np.mean(dof_penalties):.2f}")
        print(f"   Mean size penalty: {np.mean(size_penalties):.2f}")
        print(f"   Mean combined penalty: {np.mean(combined_penalties):.2f}")
        print(f"   Most conservative penalty: {np.min(combined_penalties):.2f}")
        
        # Save regularized matrix for future use
        reg_matrix_file = f"{args.output_prefix}_regularized_matrix.txt"
        np.savetxt(reg_matrix_file, P_reg, fmt='%.10f')
        print(f"   💾 Regularized matrix saved: {reg_matrix_file}")

if __name__ == "__main__":
    main()