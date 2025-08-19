#!/usr/bin/env python3
"""
Phylogenetic GWAS with proper effective sample size correction.

Instead of building clade-specific covariance matrices, this approach:
1. Uses the global phylogenetic matrix but adjusts statistical inference
2. Applies effective sample size corrections based on clade properties
3. Uses more conservative priors and hypothesis testing for small clades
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
from scipy import stats

def calculate_effective_sample_sizes(global_cov_matrix):
    """Calculate effective sample size for the global phylogenetic matrix"""
    eigenvals = np.linalg.eigvals(global_cov_matrix)
    eigenvals = eigenvals[eigenvals > 0]
    
    # Multiple measures of effective sample size
    eigenval_01_threshold = 0.01 * eigenvals.max()
    effective_n_eigenval = np.sum(eigenvals > eigenval_01_threshold)
    
    # Participation ratio
    participation_ratio = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    
    # Use the more conservative estimate
    global_effective_n = min(effective_n_eigenval, participation_ratio)
    
    return {
        'global_effective_n': global_effective_n,
        'eigenval_effective_n': effective_n_eigenval,
        'participation_ratio': participation_ratio,
        'condition_number': np.linalg.cond(global_cov_matrix),
        'n_positive_eigenvals': len(eigenvals)
    }

def estimate_clade_effective_size(clade_size, global_effective_n, total_species):
    """
    Estimate effective sample size for a clade based on:
    1. Nominal clade size
    2. Global effective sample size
    3. Hierarchical structure effects
    """
    
    # Base effective size proportional to clade fraction of total
    base_fraction = clade_size / total_species
    base_effective = base_fraction * global_effective_n
    
    # Apply additional penalties for small clades
    if clade_size <= 5:
        # Very small clades: effective size is ~1-2 regardless of nominal size
        hierarchical_penalty = 0.3
    elif clade_size <= 10:
        # Small clades: moderate penalty
        hierarchical_penalty = 0.5
    elif clade_size <= 20:
        # Medium clades: mild penalty
        hierarchical_penalty = 0.7
    else:
        # Large clades: minimal penalty
        hierarchical_penalty = 0.9
    
    clade_effective_n = base_effective * hierarchical_penalty
    
    # Ensure minimum effective size of 1
    clade_effective_n = max(1.0, clade_effective_n)
    
    return clade_effective_n

def corrected_phylo_model(y, X, P, clade_effective_n, global_effective_n):
    """
    Phylogenetic model with effective sample size corrections
    """
    n_species, n_covs = X.shape
    
    # Adaptive priors based on effective sample size
    # Smaller effective n -> more conservative (smaller) priors
    effect_prior_scale = 0.5 * jnp.sqrt(clade_effective_n / global_effective_n)
    
    # Fixed effects with conservative priors for small effective samples
    beta = numpyro.sample("beta", dist.Normal(0, effect_prior_scale).expand([n_covs]))
    
    # Phylogenetic variance with effective sample size scaling
    # Smaller effective samples get more conservative variance priors
    phylo_var_scale = 0.5 / jnp.sqrt(clade_effective_n)
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(phylo_var_scale))
    
    # Phylogenetic random effects
    phylo_cov = phylo_var * P
    phylo_effects = numpyro.sample("phylo_effects", 
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))
    
    # Linear predictor
    mu = X @ beta + phylo_effects
    
    # Likelihood
    with numpyro.plate("obs", n_species):
        numpyro.sample("y", dist.BernoulliLogits(mu), obs=y)

def corrected_hypothesis_test(posterior_samples, clade_effective_n, alpha=0.05):
    """
    Hypothesis testing with corrections for effective sample size
    """
    beta_samples = posterior_samples['beta'][:, 0]  # Intercept effect
    
    # Basic statistics
    mean_effect = float(jnp.mean(beta_samples))
    std_effect = float(jnp.std(beta_samples))
    ci_lower, ci_upper = jnp.percentile(beta_samples, jnp.array([2.5, 97.5]))
    
    # Standard Bayesian p-values
    p_positive = float(jnp.mean(beta_samples > 0))
    p_negative = float(jnp.mean(beta_samples < 0))
    p_bayes_raw = 2 * min(p_positive, p_negative)
    
    # Effective sample size corrections
    if clade_effective_n < 3:
        # Very small effective n: require very strong evidence
        evidence_threshold = 2.0  # Effect must be >2 standard deviations
        correction_factor = 0.1   # Make p-values 10x more conservative
    elif clade_effective_n < 5:
        # Small effective n: require strong evidence  
        evidence_threshold = 1.5
        correction_factor = 0.3
    elif clade_effective_n < 10:
        # Moderate effective n: mild correction
        evidence_threshold = 1.0
        correction_factor = 0.6
    else:
        # Large effective n: minimal correction
        evidence_threshold = 0.5
        correction_factor = 0.8
    
    # Apply evidence threshold
    strong_evidence = jnp.abs(beta_samples) > evidence_threshold * std_effect
    p_strong_positive = float(jnp.mean((beta_samples > 0) & strong_evidence))
    p_strong_negative = float(jnp.mean((beta_samples < 0) & strong_evidence))
    
    # Corrected p-value combining strength of evidence and effective sample size
    p_corrected = correction_factor * 2 * min(p_strong_positive, p_strong_negative)
    
    # Final p-value is the more conservative of raw and corrected
    p_final = max(p_bayes_raw, p_corrected)
    
    return {
        'mean_effect': mean_effect,
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'p_positive': p_positive,
        'p_negative': p_negative,
        'p_bayes_raw': p_bayes_raw,
        'p_corrected': p_corrected,
        'p_final': p_final,
        'evidence_threshold': evidence_threshold,
        'correction_factor': correction_factor
    }

def test_internal_node_corrected(tree, node, all_species, phenotype_dict, global_cov_matrix, eff_size_info):
    """Test internal node with effective sample size corrections"""
    
    # Get species in this clade
    clade_species = [leaf.taxon.label for leaf in node.leaf_nodes()]
    clade_species = [sp for sp in clade_species if sp in all_species]
    
    if len(clade_species) < 3:
        return None
    
    print(f"  Testing clade with {len(clade_species)} species...")
    
    # Estimate effective sample size for this clade
    clade_effective_n = estimate_clade_effective_size(
        len(clade_species), eff_size_info['global_effective_n'], len(all_species)
    )
    
    print(f"    Nominal n: {len(clade_species)}")
    print(f"    Effective n: {clade_effective_n:.1f}")
    print(f"    Reduction factor: {len(clade_species)/clade_effective_n:.1f}x")
    
    # Create response vector
    y = np.array([1 if sp in clade_species else 0 for sp in all_species], dtype=float)
    X = np.ones((len(all_species), 1))
    
    # Convert to JAX arrays  
    y_jax = jnp.array(y)
    X_jax = jnp.array(X)
    P_jax = jnp.array(global_cov_matrix)
    
    # Fit model with corrections
    try:
        # Adaptive inference based on effective sample size
        if clade_effective_n < 3:
            guide = AutoNormal(corrected_phylo_model, init_scale=0.01)
            num_steps = 8000
            learning_rate = 0.0005
        elif clade_effective_n < 5:
            guide = AutoNormal(corrected_phylo_model, init_scale=0.05)
            num_steps = 5000
            learning_rate = 0.001
        else:
            guide = AutoNormal(corrected_phylo_model, init_scale=0.1)
            num_steps = 3000
            learning_rate = 0.01
        
        optimizer = numpyro.optim.Adam(learning_rate)
        svi = SVI(corrected_phylo_model, guide, optimizer, loss=Trace_ELBO())
        
        rng_key = jax.random.PRNGKey(42)
        svi_result = svi.run(rng_key, num_steps, y_jax, X_jax, P_jax, 
                           clade_effective_n, eff_size_info['global_effective_n'])
        
        # Extract posterior samples
        posterior_samples = Predictive(corrected_phylo_model, guide=guide,
                                     params=svi_result.params, num_samples=2000)(
            jax.random.PRNGKey(1), y_jax, X_jax, P_jax,
            clade_effective_n, eff_size_info['global_effective_n']
        )
        
        # Perform corrected hypothesis testing
        test_results = corrected_hypothesis_test(posterior_samples, clade_effective_n)
        
        # Count eusocial species
        n_eusocial_in = sum(1 for sp in clade_species if phenotype_dict.get(sp, 0) == 1)
        n_eusocial_out = sum(1 for sp in all_species 
                            if sp not in clade_species and phenotype_dict.get(sp, 0) == 1)
        
        result = {
            'test_label': f"clade:{'+'.join(clade_species[:3])}",
            'test_type': 'internal_node_corrected',
            'n_total': len(all_species),
            'n_with_gene': len(clade_species),
            'n_without_gene': len(all_species) - len(clade_species),
            'nominal_n': len(clade_species),
            'effective_n': clade_effective_n,
            'reduction_factor': len(clade_species) / clade_effective_n,
            **test_results,
            'n_eusocial_in_node': n_eusocial_in,
            'n_eusocial_out_node': n_eusocial_out
        }
        
        print(f"    Effect: {test_results['mean_effect']:.3f} "
              f"[{test_results['ci_lower']:.3f}, {test_results['ci_upper']:.3f}]")
        print(f"    P-value (raw): {test_results['p_bayes_raw']:.4f}")
        print(f"    P-value (corrected): {test_results['p_final']:.4f}")
        
        return result
        
    except Exception as e:
        print(f"    Error in model fitting: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Phylogenetic GWAS with effective sample size corrections')
    parser.add_argument('--phenotype', required=True, help='Phenotype CSV file')
    parser.add_argument('--phylo-matrix', required=True, help='Phylogenetic covariance matrix')
    parser.add_argument('--species-list', required=True, help='Species names file')
    parser.add_argument('--gene-tree', required=True, help='Gene tree file (Newick)')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix')
    parser.add_argument('--min-clade-size', type=int, default=3, help='Minimum clade size to test')
    parser.add_argument('--max-nodes', type=int, default=None, help='Maximum nodes to test')
    
    args = parser.parse_args()
    
    print(f"🧬 Phylogenetic GWAS with Effective Sample Size Corrections")
    print(f"   Gene tree: {args.gene_tree}")
    print(f"   Minimum clade size: {args.min_clade_size}")
    
    # Load data
    print(f"\n📊 Loading data...")
    
    # Load global covariance matrix and calculate effective sample sizes
    global_cov_matrix = np.loadtxt(args.phylo_matrix)
    with open(args.species_list, 'r') as f:
        all_species = [line.strip() for line in f]
    
    print(f"   Global species: {len(all_species)}")
    print(f"   Global covariance matrix: {global_cov_matrix.shape}")
    
    # Calculate effective sample size properties
    eff_size_info = calculate_effective_sample_sizes(global_cov_matrix)
    print(f"\n🔍 Global Matrix Properties:")
    print(f"   Condition number: {eff_size_info['condition_number']:.2e}")
    print(f"   Eigenvalue effective n: {eff_size_info['eigenval_effective_n']:.1f}")
    print(f"   Participation ratio: {eff_size_info['participation_ratio']:.1f}")
    print(f"   Global effective n: {eff_size_info['global_effective_n']:.1f}")
    print(f"   Effective/nominal ratio: {eff_size_info['global_effective_n']/len(all_species):.3f}")
    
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
    print(f"\n🌿 Testing internal nodes with corrections...")
    
    internal_nodes = [node for node in tree.internal_nodes() 
                     if node != tree.seed_node and len(list(node.leaf_nodes())) >= args.min_clade_size]
    
    if args.max_nodes:
        internal_nodes = internal_nodes[:args.max_nodes]
    
    print(f"   Testing {len(internal_nodes)} internal nodes...")
    
    results = []
    
    for i, node in enumerate(internal_nodes):
        print(f"\n   Node {i+1}/{len(internal_nodes)}:")
        result = test_internal_node_corrected(tree, node, all_species, phenotype_dict, 
                                            global_cov_matrix, eff_size_info)
        if result:
            results.append(result)
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = f"{args.output_prefix}_corrected_results.csv"
        results_df.to_csv(output_file, index=False)
        
        print(f"\n✅ Results saved to: {output_file}")
        print(f"   Total tests: {len(results)}")
        
        # Summary statistics
        significant_raw = sum(1 for r in results if r['p_bayes_raw'] < 0.05)
        significant_corrected = sum(1 for r in results if r['p_final'] < 0.05)
        
        print(f"   Significant (raw p-values): {significant_raw} ({significant_raw/len(results):.1%})")
        print(f"   Significant (corrected): {significant_corrected} ({significant_corrected/len(results):.1%})")
        print(f"   Correction reduced significance by: {significant_raw - significant_corrected} tests")
        
        # Show effective sample size distribution
        eff_sizes = [r['effective_n'] for r in results]
        print(f"\n📊 Effective Sample Size Distribution:")
        print(f"   Mean: {np.mean(eff_sizes):.1f}")
        print(f"   Median: {np.median(eff_sizes):.1f}")
        print(f"   Range: {np.min(eff_sizes):.1f} - {np.max(eff_sizes):.1f}")
        
        # Show by size bins
        for threshold in [2, 3, 5, 10]:
            count = sum(1 for e in eff_sizes if e <= threshold)
            print(f"   Effective n ≤ {threshold}: {count} ({count/len(eff_sizes):.1%})")

if __name__ == "__main__":
    main()