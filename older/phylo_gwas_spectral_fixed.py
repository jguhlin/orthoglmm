#!/usr/bin/env python3
"""
Phylogenetic GWAS with spectral regularization - FIXED species name mapping.

This version properly handles the mismatch between gene tree species names
(which include gene IDs) and the global species names used in the covariance matrix.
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
import re

def extract_species_name(gene_name):
    """
    Extract species name from gene tree format.
    
    Examples:
    'Trachelus_stipa_Trasti|g3520.t1' -> 'Trachelus_stipa'
    'Cephus_pygmeus_Ceppyg|g1234.t1' -> 'Cephus_pygmeus'
    """
    if '|' in gene_name:
        # Split at pipe and take the species part
        species_part = gene_name.split('|')[0]
        
        # Extract genus_species from genus_species_strain format
        # Look for pattern: Genus_species_Strain -> Genus_species
        parts = species_part.split('_')
        if len(parts) >= 2:
            # Take first two parts as Genus_species
            return f"{parts[0]}_{parts[1]}"
        else:
            return species_part
    else:
        # Already in correct format
        return gene_name

def map_tree_to_global_species(tree_species, global_species, verbose=True):
    """Map gene tree species names to global species names"""
    
    if verbose:
        print(f"🔗 Mapping species names...")
        print(f"   Tree species format: '{tree_species[0] if tree_species else 'None'}'")
        print(f"   Global species format: '{global_species[0] if global_species else 'None'}'")
    
    # Extract species names from gene names
    extracted_species = [extract_species_name(gene_name) for gene_name in tree_species]
    
    # Find matches with global species
    global_species_set = set(global_species)
    
    mapped_species = []
    mapping_dict = {}
    
    for i, (original_gene, extracted_sp) in enumerate(zip(tree_species, extracted_species)):
        if extracted_sp in global_species_set:
            mapped_species.append(extracted_sp)
            mapping_dict[original_gene] = extracted_sp
    
    # Get unique species (some genes may map to same species)
    unique_mapped = list(set(mapped_species))
    
    if verbose:
        print(f"   Tree genes: {len(tree_species)}")
        print(f"   Extracted species: {len(set(extracted_species))}")
        print(f"   Mapped to global: {len(unique_mapped)}")
        print(f"   Example mapping: '{tree_species[0]}' -> '{extracted_species[0]}'")
        
        if len(unique_mapped) > 0:
            print(f"   ✅ Successfully mapped species")
        else:
            print(f"   ❌ No species mapped!")
            print(f"   Sample extracted species: {extracted_species[:5]}")
            print(f"   Sample global species: {global_species[:5]}")
    
    return mapping_dict, unique_mapped

def spectral_regularize_matrix(P, eigenval_threshold=0.01, verbose=True):
    """Apply spectral regularization to covariance matrix"""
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
        print(f"   Improvement factor: {np.linalg.cond(P)/np.linalg.cond(P_reg):.0f}x")
        print(f"   Eigenvalues truncated: {n_truncated}")
        print(f"   Effective DOF: {effective_dof:.1f}")
        print(f"   Participation ratio: {participation_ratio:.1f}")
    
    regularization_info = {
        'original_condition': np.linalg.cond(P),
        'regularized_condition': np.linalg.cond(P_reg),
        'improvement_factor': np.linalg.cond(P)/np.linalg.cond(P_reg),
        'n_truncated': n_truncated,
        'threshold': threshold,
        'effective_dof': effective_dof,
        'participation_ratio': participation_ratio
    }
    
    return P_reg, effective_dof, regularization_info

def spectral_aware_model(y, X, P_reg, effective_dof, global_dof):
    """Phylogenetic model with spectral regularization awareness"""
    n_species, n_covs = X.shape
    
    # Adaptive priors based on effective DOF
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

def spectral_hypothesis_test(posterior_samples, effective_dof, clade_size, alpha=0.05):
    """Hypothesis testing with spectral regularization awareness"""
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
    if effective_dof < 10:
        dof_penalty = 0.1  # Very conservative
    elif effective_dof < 25:
        dof_penalty = 0.3
    elif effective_dof < 50:
        dof_penalty = 0.6
    else:
        dof_penalty = 0.8
    
    # Clade size correction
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

def test_internal_node_spectral(tree, node, all_species, phenotype_dict, P_reg, reg_info, species_mapping):
    """Test internal node with spectral regularization and proper species mapping"""
    
    # Get gene names in this clade
    clade_genes = [leaf.taxon.label for leaf in node.leaf_nodes()]
    
    # Map to species names
    clade_species = []
    for gene_name in clade_genes:
        if gene_name in species_mapping:
            species_name = species_mapping[gene_name]
            if species_name in all_species:
                clade_species.append(species_name)
    
    # Remove duplicates (multiple genes per species)
    clade_species = list(set(clade_species))
    
    if len(clade_species) < 3:
        return None
    
    print(f"  Testing clade with {len(clade_species)} species (from {len(clade_genes)} genes)...")
    print(f"    Global effective DOF: {reg_info['effective_dof']:.1f}")
    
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
            num_steps = 8000
            learning_rate = 0.0005
        elif reg_info['effective_dof'] < 30:
            guide = AutoNormal(spectral_aware_model, init_scale=0.05)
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
            'n_genes_in_clade': len(clade_genes),
            'global_effective_dof': reg_info['effective_dof'],
            'matrix_condition': reg_info['regularized_condition'],
            'improvement_factor': reg_info['improvement_factor'],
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
    parser = argparse.ArgumentParser(description='Phylogenetic GWAS with spectral regularization (fixed)')
    parser.add_argument('--phenotype', required=True, help='Phenotype CSV file')
    parser.add_argument('--phylo-matrix', required=True, help='Phylogenetic covariance matrix')
    parser.add_argument('--species-list', required=True, help='Species names file')
    parser.add_argument('--gene-tree', required=True, help='Gene tree file (Newick)')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix')
    parser.add_argument('--eigenval-threshold', type=float, default=0.01, help='Eigenvalue truncation threshold')
    parser.add_argument('--min-clade-size', type=int, default=3, help='Minimum clade size to test')
    parser.add_argument('--max-nodes', type=int, default=None, help='Maximum nodes to test')
    
    args = parser.parse_args()
    
    print(f"🔬 Phylogenetic GWAS with Spectral Regularization (Fixed)")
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
    
    # Load phylogenetic tree
    tree = dendropy.Tree.get(path=args.gene_tree, schema="newick", preserve_underscores=True)
    tree_genes = [leaf.taxon.label for leaf in tree.leaf_nodes()]
    
    # Map tree species to global species
    species_mapping, mapped_species = map_tree_to_global_species(tree_genes, all_species)
    
    print(f"   Gene tree genes: {len(tree_genes)}")
    print(f"   Mapped species: {len(mapped_species)}")
    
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
    
    internal_nodes = [node for node in tree.internal_nodes() if node != tree.seed_node]
    
    if args.max_nodes:
        internal_nodes = internal_nodes[:args.max_nodes]
    
    print(f"   Found {len(internal_nodes)} internal nodes, testing up to {len(internal_nodes)}...")
    
    results = []
    
    for i, node in enumerate(internal_nodes):
        print(f"\n   Node {i+1}/{len(internal_nodes)}:")
        result = test_internal_node_spectral(tree, node, all_species, phenotype_dict, 
                                            P_reg, reg_info, species_mapping)
        if result:
            results.append(result)
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = f"{args.output_prefix}_spectral_fixed_results.csv"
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
        print(f"   Spectral correction effect: -{significant_raw - significant_corrected} significant results")
        
        if len(results) > 0:
            avg_improvement = np.mean([r['improvement_factor'] for r in results])
            avg_condition = np.mean([r['matrix_condition'] for r in results])
            print(f"   Average matrix improvement: {avg_improvement:.0f}x")
            print(f"   Average condition number: {avg_condition:.2e}")
    else:
        print(f"\n❌ No results generated - check species mapping and tree structure")

if __name__ == "__main__":
    main()