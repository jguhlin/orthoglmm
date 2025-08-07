#!/usr/bin/env python3
"""
Phylogenetic GWAS CLI Tool
Run phylogenetic association tests for gene families

Usage:
    python phylo_gwas_cli.py \
        --phenotype GC_master.csv \
        --phylo-matrix covariance_matrix.txt \
        --species-list species_names.txt \
        --gene-tree OG0002328_tree.txt \
        --output-prefix OG0002328_results \
        --phenotype-column Eusocial \
        [--global-null-model global_null.pkl] \
        [--svi-steps 5000] \
        [--num-draws 1000] \
        [--min-node-size 3] \
        [--verbose]
"""

import argparse
import os
import sys
import pickle
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpy as np
import pandas as pd
import dendropy
from typing import Dict, Tuple, Optional, List
from functools import partial
from numpyro.infer import SVI, MCMC, NUTS, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam
from numpyro.infer.reparam import LocScaleReparam
from numpyro.handlers import reparam

# JAX setup
def setup_jax():
    """Setup JAX configuration."""
    print(f"JAX Device Count: {jax.local_device_count()}, CPU Count: {os.cpu_count()}")
    _default_num_chains = max(2, jax.local_device_count(), os.cpu_count())
    numpyro.set_host_device_count(_default_num_chains)
    print(f"Using {jax.local_device_count()} devices, setting default number of chains to {_default_num_chains}")

@partial(jax.jit, static_argnames=("near_pd", "eps"))
def _preprocess(
    X: jnp.ndarray,
    y: jnp.ndarray,
    P: jnp.ndarray,
    near_pd: bool = False,
    eps: float = 1e-4,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict]:
    """Validate inputs, standardize X/y, and produce a PD, correlation-scaled kinship Cholesky."""
    n = y.shape[0]

    # Center response
    y_mean = jnp.mean(y)
    y_ctr = y - y_mean

    # Standardize covariates
    X_means = jnp.mean(X, axis=0)
    X_center = X - X_means
    X_stds = jnp.std(X_center, axis=0)
    X_stds = jnp.where(X_stds > 0, X_stds, 1.0)
    X_std = X_center / X_stds

    # Symmetrize P
    P_sym = (P + P.T) * 0.5
    # Force diagonal to 1.0
    P_sym = P_sym.at[jnp.arange(n), jnp.arange(n)].set(1.0)

    # Initial PD enforcement
    eigvals, eigvecs = jnp.linalg.eigh(P_sym)
    eigvals_clipped = jnp.clip(eigvals, a_min=eps)
    P_init = (eigvecs * eigvals_clipped) @ eigvecs.T

    # Correlation-scale
    diag = jnp.sqrt(jnp.diag(P_init))
    diag_safe = jnp.where(diag > eps, diag, eps)
    P_corr = P_init / (diag_safe[:, None] * diag_safe[None, :])
    P_corr = (P_corr + P_corr.T) * 0.5

    # Final jitter adjustment
    P_final = P_corr + eps * jnp.eye(n)

    # Cholesky decomposition
    L = jnp.linalg.cholesky(P_final)

    stats = {"X_means": X_means, "X_stds": X_stds, "y_mean": y_mean}
    return X_std, y_ctr, L, stats

def load_phenotype_data(phenotype_file: str, species_list: List[str], phenotype_column: str) -> np.ndarray:
    """Load and process phenotype data."""
    # First, check if file contains tabs by examining first line
    with open(phenotype_file, 'r') as f:
        first_line = f.readline()
        
    # Use tab separator if tabs are detected, otherwise use comma
    if '\t' in first_line:
        phenos = pd.read_csv(phenotype_file, sep='\t')
    else:
        phenos = pd.read_csv(phenotype_file)
    
    # Clean column names (strip whitespace) FIRST
    phenos.columns = [col.strip() for col in phenos.columns]
    
    # Find species column (try common names) AFTER cleaning
    species_col = None
    for col in phenos.columns:
        if any(name in col.lower() for name in ['species', 'taxon', 'organism']):
            species_col = col
            break
    
    if species_col is None:
        raise ValueError(f"Could not find species column in {phenotype_file}. Available columns: {list(phenos.columns)}")
    
    if phenotype_column not in phenos.columns:
        raise ValueError(f"Phenotype column '{phenotype_column}' not found. Available columns: {list(phenos.columns)}")
    
    print(f"Using species column: '{species_col}'")
    print(f"Using phenotype column: '{phenotype_column}'")
    
    # Create phenotype vector
    y_values = []
    missing_species = []
    
    for species in species_list:
        # Try exact match first
        matches = phenos[phenos[species_col] == species]
        
        # If no exact match, try partial matches
        if len(matches) == 0:
            matches = phenos[phenos[species_col].str.contains(species.replace('_', ' '), case=False, na=False)]
        
        if len(matches) == 0:
            # Try with spaces instead of underscores
            species_spaced = species.replace('_', ' ')
            matches = phenos[phenos[species_col].str.contains(species_spaced, case=False, na=False)]
        
        if len(matches) == 0:
            missing_species.append(species)
            # For missing phenotype data, use the population mean
            # This is a simple imputation strategy
            y_values.append(None)  # We'll fill this later
            continue
        elif len(matches) > 1:
            print(f"Warning: Multiple matches for {species}, using first match")
        
        phenotype_val = matches[phenotype_column].iloc[0]
        
        # Handle different phenotype formats
        if isinstance(phenotype_val, str):
            if phenotype_val.lower() in ['yes', 'true', '1', 'positive']:
                y_values.append(1)
            elif phenotype_val.lower() in ['no', 'false', '0', 'negative']:
                y_values.append(0)
            else:
                raise ValueError(f"Unknown phenotype value for {species}: {phenotype_val}")
        else:
            # Assume numeric
            y_values.append(int(phenotype_val))
    
    if missing_species:
        print(f"Warning: {len(missing_species)} species not found in phenotype data:")
        for species in missing_species[:10]:  # Show first 10
            print(f"  {species}")
        if len(missing_species) > 10:
            print(f"  ... and {len(missing_species) - 10} more")
    
    # Handle missing data by imputation
    y_array = np.array(y_values, dtype=object)
    
    # Find non-missing values to compute mean
    non_missing_mask = [val is not None for val in y_values]
    if not any(non_missing_mask):
        raise ValueError("No valid phenotype data found!")
    
    non_missing_values = [y_values[i] for i in range(len(y_values)) if non_missing_mask[i]]
    population_mean = np.mean(non_missing_values)
    
    # Impute missing values with population mean (rounded for binary traits)
    final_y_values = []
    for val in y_values:
        if val is None:
            # For binary traits, round to nearest integer
            if all(v in [0, 1] for v in non_missing_values):
                final_y_values.append(int(round(population_mean)))
            else:
                final_y_values.append(population_mean)
        else:
            final_y_values.append(val)
    
    if missing_species:
        imputed_value = int(round(population_mean)) if all(v in [0, 1] for v in non_missing_values) else population_mean
        print(f"   Imputed missing phenotype values with population mean: {imputed_value}")
    
    return np.array(final_y_values, dtype=float)

def read_species_list(species_file: str) -> List[str]:
    """Read species list from file."""
    species_names = []
    with open(species_file, 'r') as f:
        for line in f:
            species = line.strip()
            if species:
                species_names.append(species)
    return species_names

def fit_or_load_global_null_model(
    y: np.ndarray,
    P: np.ndarray,
    global_null_path: Optional[str] = None,
    outcome: str = "logistic",
    svi_steps: int = 5000,
    num_draws: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
    verbose: bool = False
) -> Dict:
    """Fit or load global null model."""
    
    if global_null_path and os.path.exists(global_null_path):
        if verbose:
            print(f"🔄 Loading existing global null model from {global_null_path}")
        with open(global_null_path, 'rb') as f:
            return pickle.load(f)
    
    if verbose:
        print("🔄 Fitting global null model (phylogenetic effects only)...")
        print("   → This can be reused across ALL gene families! 🚀")
    
    y = jnp.asarray(y)
    n = y.shape[0]
    P = jnp.asarray(P)
    X_cov = jnp.ones((n, 1))  # Intercept only
    
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
    # Preprocess data
    X_std, y_ctr, L, stats = _preprocess(X_cov, y, P, near_pd=True, eps=1e-6)
    y_in = y if outcome == "logistic" else y_ctr
    
    def global_null_model(y, X, L):
        """Global null: intercept + phylogenetic random effect only."""
        n, p = X.shape
        
        # Fixed intercept
        beta = numpyro.sample("beta", dist.Normal(0.0, 10.0).expand([p]).to_event(1))
        
        # Phylogenetic variance component  
        raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(1.0))
        sig_g = jax.nn.softplus(raw_sig_g)
        numpyro.deterministic("sigma_g", sig_g)
        
        # Phylogenetic random effect
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)
        
        # Linear predictor
        eta = jnp.dot(X, beta) + u
        numpyro.deterministic("eta", eta)
        
        # Likelihood
        if outcome == "logistic":
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
        else:
            raw_sig_e = numpyro.sample("raw_sigma_e", dist.HalfCauchy(1.0))
            sig_e = jax.nn.softplus(raw_sig_e)
            numpyro.deterministic("sigma_e", sig_e)
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Normal(eta, sig_e), obs=y)
    
    # Apply reparameterization and fit
    global_null_model = reparam(global_null_model, {"u": LocScaleReparam(centered=False)})
    guide = AutoNormal(global_null_model)
    
    optim = Adam(1e-4)
    svi = SVI(global_null_model, guide, optim, Trace_ELBO())
    svi_res = svi.run(rng_key, svi_steps, y_in, X_std, L)
    samples = Predictive(
        global_null_model, guide=guide, params=svi_res.params, num_samples=num_draws
    )(rng_key, y_in, X_std, L)
    
    null_fit = {
        "samples": samples,
        "stats": stats,
        "model_fn": global_null_model,
        "guide": guide,
        "method": "SVI",
        "L": L,
        "X_std": X_std,
        "y_processed": y_in,
        "svi_result": svi_res
    }
    
    if verbose:
        print(f"   → Global null model fitted (final ELBO: {svi_res.losses[-1]:.1f})")
    
    # Save if path provided
    if global_null_path:
        if verbose:
            print(f"   💾 Saving global null model to {global_null_path}")
        os.makedirs(os.path.dirname(global_null_path) if os.path.dirname(global_null_path) else '.', exist_ok=True)
        with open(global_null_path, 'wb') as f:
            pickle.dump(null_fit, f)
    
    return null_fit

def build_tree_structure(tree_file: str, species: List[str]) -> Tuple[dendropy.Tree, Dict, List, np.ndarray]:
    """Build tree structure and extract node information."""
    tree = dendropy.Tree.get(path=tree_file, schema="newick")
    species_to_index = {sp: idx for idx, sp in enumerate(species)}
    
    # Collect ALL internal nodes ordered by depth (root first)
    internal_nodes = []
    for node in tree.preorder_node_iter():
        if not node.is_leaf() and node.parent_node is not None:  # Skip root's parent edge
            leaves = node.leaf_nodes()
            if len(leaves) > 1:  # Only include nodes with multiple descendants
                internal_nodes.append(node)
    
    # Create root presence vector: 1 if species is in tree, 0 if not
    root_presence = np.zeros(len(species), dtype=int)
    
    # Get all species in the tree
    for leaf in tree.leaf_nodes():
        raw = leaf.taxon.label.split("|")[0]
        name = " ".join(raw.split()[:-1]).replace(" ", "_")
        idx = species_to_index.get(name)
        if idx is not None:
            root_presence[idx] = 1
    
    return tree, species_to_index, internal_nodes, root_presence

def node_to_presence_vector(node, species_to_index: Dict[str, int], n_species: int) -> np.ndarray:
    """Convert a tree node to a binary presence vector."""
    vec = np.zeros(n_species, dtype=int)
    leaves = node.leaf_nodes()
    
    for leaf in leaves:
        # Parse species name from taxon label
        raw = leaf.taxon.label.split("|")[0]
        name = " ".join(raw.split()[:-1]).replace(" ", "_")
        idx = species_to_index.get(name)
        if idx is not None:
            vec[idx] = 1
    
    return vec

def get_node_label(node) -> str:
    """Generate a human-readable label for a tree node."""
    leaves = node.leaf_nodes()
    desc = []
    for leaf in leaves[:3]:  # Use first 3 descendants for label
        lbl = leaf.taxon.label.split("|")[0]
        lbl = " ".join(lbl.split()[:-1]).replace(" ", "_")
        desc.append(lbl)
    return f"clade:{'+'.join(desc)}"

def test_gene_family_presence(
    gene_family_presence: np.ndarray,
    y: jnp.ndarray,
    P: jnp.ndarray,
    test_label: str = "gene_family_presence",
    num_draws: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
    verbose: bool = False
) -> Dict:
    """Test gene family presence vs absence across ALL species."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
    if verbose:
        print(f"🎯 Testing {test_label} (ROOT TEST)")
        print(f"    Gene family present: {gene_family_presence.sum()}/{len(gene_family_presence)} species")
        print(f"    Eusocial in present: {y[gene_family_presence==1].sum()}/{gene_family_presence.sum()}")
        print(f"    Eusocial in absent: {y[gene_family_presence==0].sum()}/{(gene_family_presence==0).sum()}")
    
    y = jnp.asarray(y)
    P = jnp.asarray(P)
    n = len(y)
    
    # Design matrix: intercept + gene family presence indicator
    X = jnp.column_stack([jnp.ones(n), jnp.asarray(gene_family_presence)])
    
    # Preprocess
    X_std, y_ctr, L, stats = _preprocess(X, y, P, near_pd=True, eps=1e-6)
    y_in = y  # Keep original for logistic
    
    def gene_family_model(y, X, L):
        """Model: intercept + gene family effect + phylogenetic random effect."""
        n, p = X.shape
        
        # Fixed effects: [intercept, gene_family_effect]
        beta = numpyro.sample("beta", dist.Normal(0.0, 2.0).expand([p]).to_event(1))
        
        # Phylogenetic variance component  
        raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(1.0))
        sig_g = jax.nn.softplus(raw_sig_g)
        numpyro.deterministic("sigma_g", sig_g)
        
        # Phylogenetic random effect
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)
        
        # Linear predictor
        eta = jnp.dot(X, beta) + u
        numpyro.deterministic("eta", eta)
        
        # Extract the gene family effect specifically
        numpyro.deterministic("gene_family_effect", beta[1])
        
        # Logistic likelihood
        with numpyro.plate("data", n):
            numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
    
    # Fit the model
    gene_model = reparam(gene_family_model, {"u": LocScaleReparam(centered=False)})
    guide = AutoNormal(gene_model)
    
    optim = Adam(1e-4)
    svi = SVI(gene_model, guide, optim, Trace_ELBO())
    svi_res = svi.run(rng_key, 3000, y_in, X_std, L)
    
    samples = Predictive(
        gene_model, guide=guide, params=svi_res.params, num_samples=num_draws
    )(rng_key, y_in, X_std, L)
    
    # Extract gene family effect posterior
    gene_effect_samples = samples["gene_family_effect"]
    
    # Compute posterior summaries
    mean_effect = float(jnp.mean(gene_effect_samples))
    ci_lower, ci_upper = jnp.percentile(gene_effect_samples, jnp.array([2.5, 97.5]))
    p_positive = float(jnp.mean(gene_effect_samples > 0))
    p_negative = float(jnp.mean(gene_effect_samples < 0))
    
    # Bayesian "p-value" (two-sided)
    p_bayes = 2 * min(p_positive, p_negative)
    
    return {
        "test_label": test_label,
        "test_type": "root_test",
        "n_total": len(y),
        "n_with_gene": int(gene_family_presence.sum()),
        "n_without_gene": int((gene_family_presence==0).sum()),
        "mean_effect": mean_effect,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "p_positive": p_positive,
        "p_negative": p_negative,
        "p_bayes": p_bayes,
        "samples": samples,
        "elbo_trace": svi_res.losses
    }

def test_internal_node(
    node_vector: np.ndarray,
    gene_family_presence: np.ndarray,
    y: jnp.ndarray,
    P: jnp.ndarray,
    node_label: str = "unknown",
    num_draws: int = 1000,
    min_node_size: int = 3,
    rng_key: Optional[jax.random.PRNGKey] = None,
) -> Dict:
    """Test internal node among species that HAVE the gene family."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
    # Filter to species that have the gene family
    has_gene_indices = np.where(gene_family_presence == 1)[0]
    
    if len(has_gene_indices) < 10:  # Need reasonable sample size
        return {"error": "Too few species with gene family", "n_species": len(has_gene_indices)}
    
    # Among species with gene family, which are in this clade?
    y_subset = jnp.array(y)[has_gene_indices]
    P_subset = P[has_gene_indices][:, has_gene_indices]
    node_membership = node_vector[has_gene_indices]  # 1 if in this clade, 0 if not
    
    if node_membership.sum() < min_node_size or node_membership.sum() > len(has_gene_indices) - min_node_size:
        return {"error": "Node too small or too large", "n_in_node": int(node_membership.sum())}
    
    # Design matrix: intercept + node membership
    X = jnp.column_stack([jnp.ones(len(has_gene_indices)), jnp.asarray(node_membership)])
    
    # Preprocess
    X_std, y_ctr, L, stats = _preprocess(X, y_subset, P_subset, eps=1e-6)
    y_in = y_subset  # Keep original for logistic
    
    def internal_node_model(y, X, L):
        """Model: intercept + node membership effect + phylogenetic random effect."""
        n, p = X.shape
        
        # Fixed effects: [intercept, node_effect]
        beta = numpyro.sample("beta", dist.Normal(0.0, 2.0).expand([p]).to_event(1))
        
        # Phylogenetic variance
        raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(1.0))
        sig_g = jax.nn.softplus(raw_sig_g)
        numpyro.deterministic("sigma_g", sig_g)
        
        # Phylogenetic random effect 
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)
        
        # Linear predictor
        eta = jnp.dot(X, beta) + u
        numpyro.deterministic("eta", eta)
        
        # Extract the node effect specifically
        numpyro.deterministic("node_effect", beta[1])
        
        # Logistic likelihood
        with numpyro.plate("data", n):
            numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
    
    # Fit the model
    node_model = reparam(internal_node_model, {"u": LocScaleReparam(centered=False)})
    guide = AutoNormal(node_model)
    
    optim = Adam(1e-4)
    svi = SVI(node_model, guide, optim, Trace_ELBO())
    svi_res = svi.run(rng_key, 1500, y_in, X_std, L)  # Shorter for speed
    
    samples = Predictive(
        node_model, guide=guide, params=svi_res.params, num_samples=num_draws
    )(rng_key, y_in, X_std, L)
    
    # Extract node effect posterior
    node_effect_samples = samples["node_effect"]
    
    # Compute posterior summaries
    mean_effect = float(jnp.mean(node_effect_samples))
    ci_lower, ci_upper = jnp.percentile(node_effect_samples, jnp.array([2.5, 97.5]))
    p_positive = float(jnp.mean(node_effect_samples > 0))
    p_negative = float(jnp.mean(node_effect_samples < 0))
    
    # Bayesian "p-value" (two-sided)
    p_bayes = 2 * min(p_positive, p_negative)
    
    return {
        "test_label": node_label,
        "test_type": "internal_node",
        "n_with_gene": len(has_gene_indices), 
        "n_in_node": int(node_membership.sum()),
        "n_eusocial_in_node": int(y_subset[node_membership==1].sum()),
        "n_eusocial_out_node": int(y_subset[node_membership==0].sum()),
        "mean_effect": mean_effect,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "p_positive": p_positive,
        "p_negative": p_negative,
        "p_bayes": p_bayes,
        "samples": samples,
        "elbo_trace": svi_res.losses
    }

def run_phylo_gwas(
    phenotype_file: str,
    phylo_matrix_file: str,
    species_list_file: str,
    gene_tree_file: str,
    output_prefix: str,
    phenotype_column: str = "Eusocial",
    global_null_model: Optional[str] = None,
    svi_steps: int = 5000,
    num_draws: int = 1000,
    min_node_size: int = 3,
    verbose: bool = False
) -> None:
    """Run complete phylogenetic GWAS analysis."""
    
    if verbose:
        print("="*80)
        print("PHYLOGENETIC GWAS CLI")
        print("="*80)
        print(f"Gene tree: {gene_tree_file}")
        print(f"Phenotype: {phenotype_file} (column: {phenotype_column})")
        print(f"Phylo matrix: {phylo_matrix_file}")
        print(f"Species list: {species_list_file}")
        print(f"Output prefix: {output_prefix}")
    
    # Load data
    if verbose:
        print("\n1. Loading data...")
    
    species = read_species_list(species_list_file)
    y_phenotype = load_phenotype_data(phenotype_file, species, phenotype_column)
    P = np.loadtxt(phylo_matrix_file)
    
    if verbose:
        print(f"   Loaded {len(species)} species")
        print(f"   Phenotype: {y_phenotype.sum()}/{len(y_phenotype)} positive ({100*y_phenotype.mean():.1f}%)")
        print(f"   Phylo matrix: {P.shape[0]}x{P.shape[1]}")
    
    # Fit or load global null model
    if verbose:
        print("\n2. Global null model...")
    
    global_null_fit = fit_or_load_global_null_model(
        y=y_phenotype,
        P=P, 
        global_null_path=global_null_model,
        outcome="logistic",
        svi_steps=svi_steps,
        num_draws=num_draws,
        rng_key=jax.random.PRNGKey(42),
        verbose=verbose
    )
    
    # Process gene tree
    if verbose:
        print("\n3. Processing gene tree...")
    
    tree, species_to_index, internal_nodes, gene_family_presence = build_tree_structure(gene_tree_file, species)
    
    if verbose:
        print(f"   Gene family spans: {gene_family_presence.sum()}/{len(species)} species ({100*gene_family_presence.mean():.1f}%)")
        print(f"   Internal nodes: {len(internal_nodes)}")
    
    # Test root (gene family presence vs absence)
    if verbose:
        print("\n4. Testing gene family presence vs absence...")
    
    root_result = test_gene_family_presence(
        gene_family_presence=gene_family_presence,
        y=y_phenotype,
        P=P,
        test_label=f"{os.path.basename(gene_tree_file)}_presence",
        num_draws=num_draws,
        rng_key=jax.random.PRNGKey(123),
        verbose=verbose
    )
    
    if verbose:
        print(f"\n   ROOT TEST RESULTS:")
        print(f"     Effect: {root_result['mean_effect']:.3f} [{root_result['ci_lower']:.3f}, {root_result['ci_upper']:.3f}]")
        print(f"     P-value: {root_result['p_bayes']:.3f}")
        
        if root_result['p_bayes'] < 0.05:
            print(f"     *** SIGNIFICANT ***")
        elif root_result['p_bayes'] < 0.10:
            print(f"     ** SUGGESTIVE **")
    
    # Test internal nodes
    if verbose:
        print(f"\n5. Testing internal nodes...")
        print(f"   Testing {len(internal_nodes)} internal nodes...")
    
    internal_results = []
    
    for i, node in enumerate(internal_nodes):
        node_vector = node_to_presence_vector(node, species_to_index, len(species))
        node_label = get_node_label(node)
        
        result = test_internal_node(
            node_vector=node_vector,
            gene_family_presence=gene_family_presence,
            y=y_phenotype,
            P=P,
            node_label=node_label,
            num_draws=num_draws,
            min_node_size=min_node_size,
            rng_key=jax.random.PRNGKey(200 + i)
        )
        
        if "error" not in result:
            internal_results.append(result)
            
            if verbose:
                sig_flag = ""
                if result['p_bayes'] < 0.05:
                    sig_flag = " *** SIG ***"
                elif result['p_bayes'] < 0.10:
                    sig_flag = " ** SUG **"
                
                print(f"     {i+1:2d}/{len(internal_nodes)}: {node_label[:35]:35} | "
                      f"Effect: {result['mean_effect']:6.3f} | "
                      f"p={result['p_bayes']:.3f}{sig_flag}")
        elif verbose:
            print(f"     {i+1:2d}/{len(internal_nodes)}: {node_label[:35]:35} | SKIPPED ({result['error']})")
    
    # Save results
    if verbose:
        print(f"\n6. Saving results...")
    
    all_results = [root_result] + internal_results
    results_df = pd.DataFrame(all_results)
    
    # Remove samples column for CSV (too large)
    results_csv = results_df.drop(columns=['samples', 'elbo_trace'], errors='ignore')
    results_csv.to_csv(f'{output_prefix}_results.csv', index=False)
    
    # Save full results with samples as pickle
    with open(f'{output_prefix}_full_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    
    # Summary
    if verbose:
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        
        print(f"\n🎯 ROOT TEST:")
        print(f"   Effect: {root_result['mean_effect']:.3f} [{root_result['ci_lower']:.3f}, {root_result['ci_upper']:.3f}]")
        print(f"   P-value: {root_result['p_bayes']:.3f}")
        
        if internal_results:
            internal_df = pd.DataFrame(internal_results)
            sig_nodes = internal_df[internal_df['p_bayes'] < 0.05]
            sug_nodes = internal_df[internal_df['p_bayes'] < 0.10]
            
            print(f"\n🔍 INTERNAL NODES ({len(internal_results)} tested):")
            print(f"   Significant (p < 0.05): {len(sig_nodes)}")
            print(f"   Suggestive (p < 0.10): {len(sug_nodes)}")
            print(f"   Mean p-value: {internal_df['p_bayes'].mean():.3f}")
        
        print(f"\n💾 Results saved:")
        print(f"   CSV: {output_prefix}_results.csv")
        print(f"   Full: {output_prefix}_full_results.pkl")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phylogenetic GWAS for gene families",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python phylo_gwas_cli.py \\
        --phenotype GC_master.csv \\
        --phylo-matrix covariance_matrix.txt \\
        --species-list species_names.txt \\
        --gene-tree OG0002328_tree.txt \\
        --output-prefix OG0002328_results \\
        --phenotype-column Eusocial \\
        --verbose
    
    # With global null model reuse
    python phylo_gwas_cli.py \\
        --phenotype GC_master.csv \\
        --phylo-matrix covariance_matrix.txt \\
        --species-list species_names.txt \\
        --gene-tree OG0002328_tree.txt \\
        --output-prefix OG0002328_results \\
        --phenotype-column Eusocial \\
        --global-null-model global_null.pkl \\
        --verbose
        """
    )
    
    # Required arguments
    parser.add_argument('--phenotype', required=True,
                       help='Phenotype file (CSV/TSV with species and phenotype columns)')
    parser.add_argument('--phylo-matrix', required=True,
                       help='Phylogenetic relatedness matrix file (text format)')
    parser.add_argument('--species-list', required=True,
                       help='Species list file (one species per line)')
    parser.add_argument('--gene-tree', required=True,
                       help='Gene family tree file (Newick format)')
    parser.add_argument('--output-prefix', required=True,
                       help='Output file prefix')
    parser.add_argument('--phenotype-column', required=True,
                       help='Phenotype column name')
    
    # Optional arguments
    parser.add_argument('--global-null-model', 
                       help='Path to save/load global null model (for reuse across gene families)')
    parser.add_argument('--svi-steps', type=int, default=5000,
                       help='Number of SVI optimization steps (default: 5000)')
    parser.add_argument('--num-draws', type=int, default=1000,
                       help='Number of posterior samples (default: 1000)')
    parser.add_argument('--min-node-size', type=int, default=3,
                       help='Minimum species per node for testing (default: 3)')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Setup JAX
    setup_jax()
    
    # Run analysis
    try:
        run_phylo_gwas(
            phenotype_file=args.phenotype,
            phylo_matrix_file=args.phylo_matrix,
            species_list_file=args.species_list,
            gene_tree_file=args.gene_tree,
            output_prefix=args.output_prefix,
            phenotype_column=args.phenotype_column,
            global_null_model=args.global_null_model,
            svi_steps=args.svi_steps,
            num_draws=args.num_draws,
            min_node_size=args.min_node_size,
            verbose=args.verbose
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()