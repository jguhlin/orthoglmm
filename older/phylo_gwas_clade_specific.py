#!/usr/bin/env python3
"""
Improved phylogenetic GWAS with clade-specific covariance matrices
and proper effective sample size calculations.

This addresses the issue where global phylogenetic relatedness matrices
don't properly control for small sample sizes in hierarchical tree testing.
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

def load_phylogenetic_tree(tree_file):
    """Load tree and extract species names"""
    tree = dendropy.Tree.get(path=tree_file, schema="newick", preserve_underscores=True)
    species_names = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    return tree, species_names

def build_clade_covariance_matrix(tree, clade_species, all_species, global_cov_matrix):
    """
    Build a clade-specific covariance matrix that properly accounts for
    within-clade dependence and effective sample size.
    
    Args:
        tree: Full phylogenetic tree
        clade_species: List of species in the clade being tested
        all_species: List of all species in the analysis
        global_cov_matrix: Global phylogenetic covariance matrix
    
    Returns:
        clade_cov: Covariance matrix for clade + outgroup comparison
        effective_n: Effective sample size for this clade
        species_indices: Mapping of species to matrix indices
    """
    print(f"  Building clade-specific covariance for {len(clade_species)} species...")
    
    # Get indices for clade species and outgroup in global matrix
    clade_indices = [all_species.index(sp) for sp in clade_species if sp in all_species]
    outgroup_indices = [i for i, sp in enumerate(all_species) if sp not in clade_species]
    
    if len(clade_indices) == 0:
        raise ValueError(f"No clade species found in global species list")
    
    # Extract relevant submatrix from global covariance
    all_relevant_indices = clade_indices + outgroup_indices
    P_subset = global_cov_matrix[np.ix_(all_relevant_indices, all_relevant_indices)]
    
    # Calculate effective sample size from eigenspectrum
    eigenvals = np.linalg.eigvals(P_subset)
    eigenvals = eigenvals[eigenvals > 0]  # Keep positive eigenvalues
    
    # Effective sample size: number of eigenvalues > 1% of maximum
    eigenval_threshold = 0.01 * eigenvals.max()
    effective_n = np.sum(eigenvals > eigenval_threshold)
    
    # Alternative effective n calculation using participation ratio
    eigenval_participation = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    
    print(f"    Clade size: {len(clade_species)}")
    print(f"    Matrix size: {P_subset.shape[0]}")
    print(f"    Eigenvalue-based effective n: {effective_n:.1f}")
    print(f"    Participation ratio effective n: {eigenval_participation:.1f}")
    print(f"    Matrix condition number: {np.linalg.cond(P_subset):.2e}")
    
    # Use more conservative effective n
    effective_n = min(effective_n, eigenval_participation)
    
    # Apply regularization if matrix is poorly conditioned
    if np.linalg.cond(P_subset) > 1e10:
        print(f"    Applying regularization due to poor conditioning...")
        regularization = 1e-6 * np.trace(P_subset) / P_subset.shape[0]
        P_subset += regularization * np.eye(P_subset.shape[0])
    
    # Ensure matrix is positive definite
    eigenvals_check = np.linalg.eigvals(P_subset)
    if np.any(eigenvals_check <= 0):
        print(f"    Applying PSD projection...")
        eigenvals_check = np.maximum(eigenvals_check, 1e-8)
        eigenvecs = np.linalg.eigh(P_subset)[1]
        P_subset = eigenvecs @ np.diag(eigenvals_check) @ eigenvecs.T
    
    # Create species mapping for this test
    species_mapping = {
        'clade_indices': list(range(len(clade_indices))),
        'outgroup_indices': list(range(len(clade_indices), len(all_relevant_indices))),
        'species_names': [all_species[i] for i in all_relevant_indices]
    }
    
    return P_subset, effective_n, species_mapping

def adaptive_prior_model(y, X, P_clade, effective_n, prior_scale=1.0):
    """
    Hierarchical Bayesian model with adaptive priors based on effective sample size.
    
    Args:
        y: Binary response (clade membership)
        X: Design matrix (intercept)
        P_clade: Clade-specific covariance matrix
        effective_n: Effective sample size for this clade
        prior_scale: Base prior scale, will be adjusted by effective_n
    """
    n_species, n_covs = X.shape
    
    # Adaptive prior scaling based on effective sample size
    # Smaller effective n -> stronger shrinkage toward zero
    adaptive_scale = prior_scale * jnp.sqrt(effective_n / n_species)
    
    # Fixed effects with adaptive priors
    beta = numpyro.sample("beta", dist.Normal(0, adaptive_scale).expand([n_covs]))
    
    # Phylogenetic random effects variance with adaptive scaling
    # Smaller clades get more conservative variance estimates
    phylo_var_scale = 1.0 / jnp.sqrt(effective_n)
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(phylo_var_scale))
    
    # Phylogenetic random effects
    phylo_cov = phylo_var * P_clade
    phylo_effects = numpyro.sample("phylo_effects", 
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))
    
    # Linear predictor
    mu = X @ beta + phylo_effects
    
    # Likelihood with effective sample size in mind
    # Use Beta-Binomial for overdispersion when effective n is small
    if effective_n < 10:
        # More conservative likelihood for small effective samples
        concentration = effective_n  # Lower concentration = more uncertainty
        alpha = numpyro.sample("alpha", dist.Gamma(concentration, 1.0))
        beta_param = numpyro.sample("beta_param", dist.Gamma(concentration, 1.0))
        
        # Convert logits to probabilities
        p = jax.nn.sigmoid(mu)
        
        # Use Beta-Binomial to account for overdispersion in small samples
        with numpyro.plate("obs", n_species):
            numpyro.sample("y", dist.BetaBinomial(1, alpha * p, beta_param * (1 - p)), obs=y)
    else:
        # Standard logistic regression for larger effective samples
        with numpyro.plate("obs", n_species):
            numpyro.sample("y", dist.BernoulliLogits(mu), obs=y)

def fit_clade_specific_model(y, X, P_clade, effective_n, num_warmup=1000, num_samples=2000):
    """Fit the adaptive Bayesian model with SVI"""
    
    # Use different inference strategies based on effective sample size
    if effective_n < 5:
        # Very conservative for tiny effective samples
        print(f"    Using ultra-conservative inference (effective_n={effective_n:.1f})")
        guide = AutoNormal(adaptive_prior_model, init_scale=0.01)
        learning_rate = 0.001
        num_steps = 5000
    elif effective_n < 15:
        # Moderate shrinkage for small effective samples  
        print(f"    Using conservative inference (effective_n={effective_n:.1f})")
        guide = AutoNormal(adaptive_prior_model, init_scale=0.1)
        learning_rate = 0.01
        num_steps = 3000
    else:
        # Standard inference for larger effective samples
        print(f"    Using standard inference (effective_n={effective_n:.1f})")
        guide = AutoNormal(adaptive_prior_model)
        learning_rate = 0.01
        num_steps = 2000
    
    # Stochastic Variational Inference
    optimizer = numpyro.optim.Adam(learning_rate)
    svi = SVI(adaptive_prior_model, guide, optimizer, loss=Trace_ELBO())
    
    # Initialize and run inference
    rng_key = jax.random.PRNGKey(42)
    svi_result = svi.run(rng_key, num_steps, y, X, P_clade, effective_n)
    
    return svi_result, guide

def test_internal_node_adaptive(tree, node, all_species, phenotype_dict, global_cov_matrix):
    """
    Test a single internal node with clade-specific covariance matrix
    and adaptive statistical model.
    """
    # Get species in this clade
    clade_species = [leaf.taxon.label for leaf in node.leaf_nodes()]
    clade_species = [sp for sp in clade_species if sp in all_species]
    
    if len(clade_species) < 3:
        return None  # Skip very small clades
    
    print(f"  Testing internal node with {len(clade_species)} species...")
    
    # Build clade-specific covariance matrix
    try:
        P_clade, effective_n, species_mapping = build_clade_covariance_matrix(
            tree, clade_species, all_species, global_cov_matrix
        )
    except Exception as e:
        print(f"    Error building clade covariance: {e}")
        return None
    
    # Skip if effective sample size is too small
    if effective_n < 2:
        print(f"    Skipping: effective sample size too small ({effective_n:.1f})")
        return None
    
    # Prepare data for this test
    n_total = len(species_mapping['species_names'])
    y = np.zeros(n_total)
    
    # Mark clade species as 1, outgroup as 0
    clade_mask = np.zeros(n_total, dtype=bool)
    clade_mask[species_mapping['clade_indices']] = True
    y[clade_mask] = 1
    
    # Design matrix (intercept only)
    X = np.ones((n_total, 1))
    
    # Convert to JAX arrays
    y_jax = jnp.array(y)
    X_jax = jnp.array(X)
    P_clade_jax = jnp.array(P_clade)
    
    # Fit adaptive model
    try:
        svi_result, guide = fit_clade_specific_model(y_jax, X_jax, P_clade_jax, effective_n)
        
        # Extract posterior samples
        posterior_samples = Predictive(adaptive_prior_model, guide=guide, 
                                     params=svi_result.params, num_samples=1000)(
            jax.random.PRNGKey(1), y_jax, X_jax, P_clade_jax, effective_n
        )
        
        beta_samples = posterior_samples['beta'][:, 0]  # Intercept effect
        
        # Calculate statistics with effective sample size adjustment
        mean_effect = float(jnp.mean(beta_samples))
        ci_lower, ci_upper = jnp.percentile(beta_samples, jnp.array([2.5, 97.5]))
        
        # Bayesian p-values adjusted for effective sample size
        p_positive = float(jnp.mean(beta_samples > 0))
        p_negative = float(jnp.mean(beta_samples < 0))
        
        # More conservative Bayesian p-value calculation for small effective n
        if effective_n < 10:
            # Require stronger evidence when effective n is small
            threshold = 0.5 / jnp.sqrt(effective_n)  # Adaptive threshold
            p_bayes = 2 * min(jnp.mean(jnp.abs(beta_samples) > threshold), 
                             1 - jnp.mean(jnp.abs(beta_samples) > threshold))
        else:
            p_bayes = 2 * min(p_positive, p_negative)
        
        # Count eusocial species in/out of clade
        n_eusocial_in = sum(1 for sp in clade_species 
                           if phenotype_dict.get(sp, 0) == 1)
        n_eusocial_out = sum(1 for sp in all_species 
                            if sp not in clade_species and phenotype_dict.get(sp, 0) == 1)
        
        result = {
            'test_label': f"clade:{'+'.join(clade_species[:3])}",
            'test_type': 'internal_node_adaptive',
            'n_total': len(all_species),
            'n_with_gene': len(clade_species),
            'n_without_gene': len(all_species) - len(clade_species),
            'mean_effect': float(mean_effect),
            'ci_lower': float(ci_lower),
            'ci_upper': float(ci_upper), 
            'p_positive': float(p_positive),
            'p_negative': float(p_negative),
            'p_bayes': float(p_bayes),
            'n_in_node': len(clade_species),
            'n_eusocial_in_node': n_eusocial_in,
            'n_eusocial_out_node': n_eusocial_out,
            'effective_n': float(effective_n),
            'matrix_condition': float(np.linalg.cond(P_clade))
        }
        
        print(f"    Effect: {mean_effect:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]")
        print(f"    P-value: {p_bayes:.4f} (effective_n={effective_n:.1f})")
        
        return result
        
    except Exception as e:
        print(f"    Error in model fitting: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Phylogenetic GWAS with clade-specific covariance')
    parser.add_argument('--phenotype', required=True, help='Phenotype CSV file')
    parser.add_argument('--phylo-matrix', required=True, help='Phylogenetic covariance matrix')
    parser.add_argument('--species-list', required=True, help='Species names file')
    parser.add_argument('--gene-tree', required=True, help='Gene tree file (Newick)')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix')
    parser.add_argument('--min-clade-size', type=int, default=3, help='Minimum clade size to test')
    parser.add_argument('--max-nodes', type=int, default=None, help='Maximum nodes to test (for debugging)')
    
    args = parser.parse_args()
    
    print(f"🧬 Phylogenetic GWAS with Clade-Specific Covariance")
    print(f"   Gene tree: {args.gene_tree}")
    print(f"   Minimum clade size: {args.min_clade_size}")
    
    # Load data
    print(f"\n📊 Loading data...")
    
    # Load phylogenetic tree
    tree, tree_species = load_phylogenetic_tree(args.gene_tree)
    print(f"   Gene tree species: {len(tree_species)}")
    
    # Load global species list and covariance matrix
    with open(args.species_list, 'r') as f:
        all_species = [line.strip() for line in f]
    
    global_cov_matrix = np.loadtxt(args.phylo_matrix)
    print(f"   Global species: {len(all_species)}")
    print(f"   Global covariance matrix: {global_cov_matrix.shape}")
    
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
    print(f"   Eusocial species: {sum(phenotype_dict.values())}")
    
    # Test root node (presence vs absence)
    print(f"\n🌳 Testing root node (gene family presence vs absence)...")
    
    # Create response vector for root test
    y_root = np.array([1 if sp in tree_species else 0 for sp in all_species], dtype=float)
    X_root = np.ones((len(all_species), 1))
    
    # Use global covariance for root test
    try:
        svi_result_root, guide_root = fit_clade_specific_model(
            jnp.array(y_root), jnp.array(X_root), jnp.array(global_cov_matrix), 
            effective_n=len(all_species) * 0.1  # Conservative effective n for root
        )
        
        # Extract root results
        posterior_samples_root = Predictive(adaptive_prior_model, guide=guide_root,
                                          params=svi_result_root.params, num_samples=1000)(
            jax.random.PRNGKey(1), jnp.array(y_root), jnp.array(X_root), 
            jnp.array(global_cov_matrix), len(all_species) * 0.1
        )
        
        beta_root = posterior_samples_root['beta'][:, 0]
        root_result = {
            'test_label': f"{Path(args.gene_tree).stem}_presence",
            'test_type': 'root_test_adaptive',
            'n_total': len(all_species),
            'n_with_gene': len(tree_species),
            'n_without_gene': len(all_species) - len(tree_species),
            'mean_effect': float(jnp.mean(beta_root)),
            'ci_lower': float(jnp.percentile(beta_root, 2.5)),
            'ci_upper': float(jnp.percentile(beta_root, 97.5)),
            'p_positive': float(jnp.mean(beta_root > 0)),
            'p_negative': float(jnp.mean(beta_root < 0)),
            'p_bayes': float(2 * min(jnp.mean(beta_root > 0), jnp.mean(beta_root < 0))),
            'effective_n': len(all_species) * 0.1
        }
        
        print(f"   Root test p-value: {root_result['p_bayes']:.4f}")
        
    except Exception as e:
        print(f"   Root test failed: {e}")
        root_result = None
    
    # Test internal nodes with clade-specific approach
    print(f"\n🌿 Testing internal nodes with adaptive covariance...")
    
    internal_nodes = [node for node in tree.internal_nodes() 
                     if node != tree.seed_node and len(list(node.leaf_nodes())) >= args.min_clade_size]
    
    if args.max_nodes:
        internal_nodes = internal_nodes[:args.max_nodes]
    
    print(f"   Testing {len(internal_nodes)} internal nodes...")
    
    results = []
    if root_result:
        results.append(root_result)
    
    for i, node in enumerate(internal_nodes):
        print(f"\n   Node {i+1}/{len(internal_nodes)}:")
        result = test_internal_node_adaptive(tree, node, all_species, phenotype_dict, global_cov_matrix)
        if result:
            results.append(result)
    
    # Save results
    results_df = pd.DataFrame(results)
    output_file = f"{args.output_prefix}_adaptive_results.csv"
    results_df.to_csv(output_file, index=False)
    
    print(f"\n✅ Results saved to: {output_file}")
    print(f"   Total tests: {len(results)}")
    if len(results) > 1:
        significant = sum(1 for r in results if r.get('p_bayes', 1) < 0.05)
        print(f"   Significant (p<0.05): {significant} ({significant/len(results):.1%})")

if __name__ == "__main__":
    main()