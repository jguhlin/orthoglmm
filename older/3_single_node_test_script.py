#!/usr/bin/env python3
"""
Single Node Testing for Gene Family GWAS - Executable Script
Converts the Jupyter notebook to a runnable script for testing performance
"""

import os
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpy as np
import pandas as pd
# import polars as pl  # Not available, using pandas instead
import dendropy
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional, List
from functools import partial
from numpyro.infer import SVI, MCMC, NUTS, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal, AutoLowRankMultivariateNormal
from numpyro.optim import Adam
from numpyro.infer.reparam import LocScaleReparam
from numpyro.handlers import reparam
from scipy import stats

# JAX setup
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

def read_species_names(file_path: str) -> List[str]:
    """Read species names from file."""
    species_names = []
    with open(file_path, "r") as f:
        for line in f:
            species = line.strip()
            if species:
                species_names.append(species)
    return species_names

def fit_null_model(
    y: jnp.ndarray,
    P: jnp.ndarray,
    X_cov: Optional[jnp.ndarray] = None,
    outcome: str = "logistic",
    method: str = "SVI",
    num_draws: int = 1000,
    svi_steps: int = 3000,
    rng_key: Optional[jax.random.PRNGKey] = None,
) -> Dict:
    """Fit null model with only phylogenetic random effects."""
    y = jnp.asarray(y)
    n = y.shape[0]
    P = jnp.asarray(P)
    X_cov = jnp.ones((n, 1)) if X_cov is None else jnp.asarray(X_cov)
    
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
    # Preprocess data
    X_std, y_ctr, L, stats = _preprocess(X_cov, y, P, near_pd=True, eps=1e-6)
    y_in = y if outcome == "logistic" else y_ctr
    
    def null_model(y, X, L):
        """Null model: intercept + phylogenetic random effect only."""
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
    null_model = reparam(null_model, {"u": LocScaleReparam(centered=False)})
    guide = AutoNormal(null_model)
    
    if method.upper() == "SVI":
        optim = Adam(1e-4)
        svi = SVI(null_model, guide, optim, Trace_ELBO())
        svi_res = svi.run(rng_key, svi_steps, y_in, X_std, L)
        samples = Predictive(
            null_model, guide=guide, params=svi_res.params, num_samples=num_draws
        )(rng_key, y_in, X_std, L)
        diagnostics = {"elbo_trace": jnp.array(svi_res.losses)}
    else:
        kernel = NUTS(null_model)
        mcmc = MCMC(kernel, num_warmup=1000, num_samples=num_draws, num_chains=3)
        mcmc.run(rng_key, y_in, X_std, L)
        samples = mcmc.get_samples()
    
    return {
        "samples": samples,
        "stats": stats,
        "model_fn": null_model,
        "guide": guide,
        "method": method,
        "L": L,
        "X_std": X_std,
        "y_processed": y_in
    }

def build_tree_structure(tree_file: str, species: List[str]) -> Tuple[dendropy.Tree, Dict, List]:
    """Build tree structure and extract node information."""
    tree = dendropy.Tree.get(path=tree_file, schema="newick")
    species_to_index = {sp: idx for idx, sp in enumerate(species)}
    
    # Collect internal nodes ordered by depth (root first)
    internal_nodes = []
    for node in tree.preorder_node_iter():
        if not node.is_leaf() and node.parent_node is not None:  # Skip root's parent edge
            leaves = node.leaf_nodes()
            if len(leaves) > 1:  # Only include nodes with multiple descendants
                internal_nodes.append(node)
    
    return tree, species_to_index, internal_nodes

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

def test_single_node(
    node_vector: np.ndarray,
    y: jnp.ndarray,
    null_fit: Dict,
    node_label: str = "unknown",
    num_draws: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
) -> Dict:
    """Test a single node by comparing full model vs null model."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
    # Filter to species present in this node
    node_indices = np.where(node_vector == 1)[0]
    if len(node_indices) < 2:
        return {"error": "Node has fewer than 2 species", "n_species": len(node_indices)}
    
    # Subset data to species in this node
    y_node = jnp.array(y)[node_indices]
    L_node = null_fit["L"][node_indices][:, node_indices]
    X_node = jnp.ones((len(node_indices), 1))  # Intercept only for the node test
    
    # Preprocess for this subset
    P_node = jnp.eye(len(node_indices))  # Identity for this subset test
    X_std, y_ctr, L_proc, stats = _preprocess(X_node, y_node, P_node, eps=1e-6)
    y_in = y_node  # Keep original for logistic
    
    def node_test_model(y, X, L):
        """Model with phylogenetic effects + node membership effect."""
        n, p = X.shape
        
        # Fixed effect for node membership (this is what we're testing)
        beta_node = numpyro.sample("beta_node", dist.Normal(0.0, 1.0))
        
        # Phylogenetic variance
        raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(1.0))
        sig_g = jax.nn.softplus(raw_sig_g)
        numpyro.deterministic("sigma_g", sig_g)
        
        # Phylogenetic random effect 
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)
        
        # Linear predictor: all species in this node get the same effect
        eta = beta_node + u  # Node effect + phylogenetic random effect
        numpyro.deterministic("eta", eta)
        
        # Logistic likelihood
        with numpyro.plate("data", n):
            numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
    
    # Fit the model
    node_model = reparam(node_test_model, {"u": LocScaleReparam(centered=False)})
    guide = AutoNormal(node_model)
    
    optim = Adam(1e-4)
    svi = SVI(node_model, guide, optim, Trace_ELBO())
    svi_res = svi.run(rng_key, 3000, y_in, X_std, L_node)
    
    samples = Predictive(
        node_model, guide=guide, params=svi_res.params, num_samples=num_draws
    )(rng_key, y_in, X_std, L_node)
    
    # Extract node effect posterior
    print(f"Available sample keys: {list(samples.keys())}")  # Debug
    beta_node_samples = samples["beta_node"]
    
    # Compute posterior summaries
    mean_effect = float(jnp.mean(beta_node_samples))
    ci_lower, ci_upper = jnp.percentile(beta_node_samples, [2.5, 97.5])
    p_positive = float(jnp.mean(beta_node_samples > 0))
    p_negative = float(jnp.mean(beta_node_samples < 0))
    
    # Bayesian "p-value" (two-sided)
    p_bayes = 2 * min(p_positive, p_negative)
    
    return {
        "node_label": node_label,
        "n_species": len(node_indices),
        "n_eusocial": int(jnp.sum(y_node)),
        "mean_effect": mean_effect,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "p_positive": p_positive,
        "p_negative": p_negative,
        "p_bayes": p_bayes,
        "samples": samples,
        "elbo_trace": svi_res.losses
    }

def compute_statistical_thresholds(n_tests: int) -> Dict[str, float]:
    """Compute statistical significance thresholds with multiple testing correction."""
    alpha_nominal = 0.05
    alpha_suggestive = 0.1
    alpha_bonferroni = alpha_nominal / n_tests
    alpha_suggestive_bonf = alpha_suggestive / n_tests
    alpha_fdr = alpha_nominal
    
    return {
        'nominal': alpha_nominal,
        'suggestive': alpha_suggestive, 
        'bonferroni': alpha_bonferroni,
        'bonferroni_suggestive': alpha_suggestive_bonf,
        'fdr_expected': alpha_fdr,
        'n_tests': n_tests
    }

def benjamini_hochberg_correction(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, float]:
    """Apply Benjamini-Hochberg FDR correction."""
    p_values = np.asarray(p_values)
    n = len(p_values)
    
    sorted_indices = np.argsort(p_values)
    sorted_pvals = p_values[sorted_indices]
    
    rejected = np.zeros(n, dtype=bool)
    adaptive_threshold = 0.0
    
    for i in range(n-1, -1, -1):
        threshold = (i + 1) / n * alpha
        if sorted_pvals[i] <= threshold:
            rejected[sorted_indices[:i+1]] = True
            adaptive_threshold = threshold
            break
    
    return rejected, adaptive_threshold

def adaptive_tree_test(
    internal_nodes: List,
    species_to_index: Dict[str, int],
    n_species: int,
    y: jnp.ndarray,
    null_fit: Dict,
    min_species: int = 5,
    max_nodes: int = 50,
    early_stopping: bool = True,
    stopping_after_n_null: int = 10
) -> Tuple[List[Dict], Dict]:
    """Adaptively test tree nodes with proper statistical framework."""
    results = []
    nodes_to_test = internal_nodes[:max_nodes]
    
    # Compute expected statistical thresholds
    n_expected_tests = min(len([n for n in nodes_to_test 
                              if node_to_presence_vector(n, species_to_index, n_species).sum() >= min_species]), 
                          max_nodes)
    thresholds = compute_statistical_thresholds(n_expected_tests)
    
    print(f"Statistical Thresholds (for ~{n_expected_tests} tests):")
    print(f"  Nominal p < 0.05")
    print(f"  Suggestive p < 0.10")
    print(f"  Bonferroni p < {thresholds['bonferroni']:.2e}")
    print(f"  FDR will be computed post-hoc\n")
    
    consecutive_null_count = 0
    
    for i, node in enumerate(nodes_to_test):
        # Convert node to presence vector
        node_vector = node_to_presence_vector(node, species_to_index, n_species)
        node_label = get_node_label(node)
        
        # Skip if too few species
        if node_vector.sum() < min_species:
            continue
            
        print(f"Testing node {i+1}/{len(nodes_to_test)}: {node_label} ({node_vector.sum()} species)")
        
        # Test this node
        result = test_single_node(
            node_vector=node_vector,
            y=y,
            null_fit=null_fit,
            node_label=node_label,
            rng_key=jax.random.PRNGKey(42 + i)
        )
        
        if "error" not in result:
            # Add node depth/position info for plotting
            result['node_index'] = len(results)
            result['tree_position'] = i
            results.append(result)
            
            # Evaluate significance
            p_val = result['p_bayes']
            significance_level = "non-significant"
            
            if p_val < thresholds['bonferroni']:
                significance_level = "genome-wide significant (Bonferroni)"
                consecutive_null_count = 0
            elif p_val < thresholds['nominal']:
                significance_level = "nominally significant"
                consecutive_null_count = 0
            elif p_val < thresholds['suggestive']:
                significance_level = "suggestive"
                consecutive_null_count = 0
            else:
                consecutive_null_count += 1
            
            print(f"  Effect: {result['mean_effect']:6.3f}, P(β>0): {result['p_positive']:.3f}, p={p_val:.2e} ({significance_level})")
            
            # Early stopping check
            if early_stopping and consecutive_null_count >= stopping_after_n_null:
                print(f"\n*** Early stopping: {consecutive_null_count} consecutive non-significant results ***")
                break
    
    # Post-hoc FDR correction
    if results:
        p_values = np.array([r['p_bayes'] for r in results])
        fdr_rejected, fdr_threshold = benjamini_hochberg_correction(p_values, alpha=0.05)
        
        # Add FDR results to each result
        for i, result in enumerate(results):
            result['fdr_significant'] = fdr_rejected[i]
        
        thresholds['fdr_threshold'] = fdr_threshold
        thresholds['n_fdr_significant'] = int(fdr_rejected.sum())
    
    return results, thresholds

def main():
    """Main execution function."""
    print("="*80)
    print("SINGLE NODE PHYLOGENETIC GWAS TEST")
    print("="*80)
    
    # Load species and phenotype data
    print("\n1. Loading data...")
    species = read_species_names("species_names.txt")
    phenos = pd.read_csv("GC_master.csv", sep="\t")
    
    # Create eusociality phenotype vector
    y_eusocial = []
    for x in species:
        row = phenos[phenos["Species "] == x]
        if len(row) == 0:
            raise ValueError(f"Species {x} not found in phenotype data")
        eusocial_val = row["Eusocial"].iloc[0]
        if eusocial_val == "No":
            y_eusocial.append(0)
        elif eusocial_val == "Yes":
            y_eusocial.append(1)
        else:
            raise ValueError(f"Unknown value in 'Eusocial' column for species {x}: {eusocial_val}")
    
    y_eusocial = np.array(y_eusocial)
    print(f"Loaded {len(species)} species with eusociality phenotype")
    print(f"Eusocial species: {y_eusocial.sum()}/{len(y_eusocial)} ({100*y_eusocial.mean():.1f}%)")
    
    # Load phylogenetic relatedness matrix
    P = np.loadtxt("covariance_matrix.txt")
    print(f"Phylogenetic matrix shape: {P.shape}")
    print(f"Matrix range: [{P.min():.4f}, {P.max():.4f}]")
    
    # Build tree structure
    tree, species_to_index, internal_nodes = build_tree_structure("OG0002328_tree.txt", species)
    print(f"Found {len(internal_nodes)} internal nodes for testing")
    
    # Fit null model once
    print("\n2. Fitting null model (phylogenetic effects only)...")
    null_fit = fit_null_model(
        y=y_eusocial,
        P=P,
        outcome="logistic",
        method="SVI",
        svi_steps=5000,
        rng_key=jax.random.PRNGKey(42)
    )
    print("Null model fitted successfully")
    
    # Test root node first
    print("\n3. Testing root node...")
    root_node = internal_nodes[0]
    root_vector = node_to_presence_vector(root_node, species_to_index, len(species))
    root_label = get_node_label(root_node)
    
    print(f"Root node: {root_label}")
    print(f"Species in root: {root_vector.sum()}/{len(species)}")
    
    root_result = test_single_node(
        node_vector=root_vector,
        y=y_eusocial,
        null_fit=null_fit,
        node_label=root_label,
        rng_key=jax.random.PRNGKey(123)
    )
    
    print(f"Root node results:")
    print(f"  Species: {root_result['n_species']} ({root_result['n_eusocial']} eusocial)")
    print(f"  Effect: {root_result['mean_effect']:.3f} [{root_result['ci_lower']:.3f}, {root_result['ci_upper']:.3f}]")
    print(f"  P(β > 0): {root_result['p_positive']:.3f}")
    print(f"  Bayesian p-value: {root_result['p_bayes']:.3f}")
    
    # Run adaptive testing
    print("\n4. Running adaptive tree testing with statistical framework...")
    all_results, stat_thresholds = adaptive_tree_test(
        internal_nodes=internal_nodes,
        species_to_index=species_to_index,
        n_species=len(species),
        y=y_eusocial,
        null_fit=null_fit,
        min_species=5,
        max_nodes=30,
        early_stopping=True,
        stopping_after_n_null=8
    )
    
    # Analyze results
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values('p_bayes')
        
        print("\n" + "="*80)
        print("STATISTICAL SUMMARY")
        print("="*80)
        print(f"Total nodes tested: {len(results_df)}")
        print(f"Bonferroni threshold: p < {stat_thresholds['bonferroni']:.2e}")
        print(f"FDR threshold: p < {stat_thresholds.get('fdr_threshold', 0):.4f}")
        print(f"FDR significant nodes: {stat_thresholds.get('n_fdr_significant', 0)}")
        
        # Count significance levels
        bonf_sig = (results_df['p_bayes'] < stat_thresholds['bonferroni']).sum()
        nominal_sig = (results_df['p_bayes'] < stat_thresholds['nominal']).sum()
        suggestive = (results_df['p_bayes'] < stat_thresholds['suggestive']).sum()
        
        print(f"\nSignificance counts:")
        print(f"  Bonferroni significant (p < {stat_thresholds['bonferroni']:.2e}): {bonf_sig}")
        print(f"  Nominally significant (p < 0.05): {nominal_sig}")
        print(f"  Suggestive (p < 0.10): {suggestive}")
        
        print("\n" + "="*80)
        print("TOP ASSOCIATIONS")
        print("="*80)
        
        for i, row in results_df.head(15).iterrows():
            sig_flag = ""
            if row['p_bayes'] < stat_thresholds['bonferroni']:
                sig_flag = " *** BONFERRONI ***"
            elif row['fdr_significant']:
                sig_flag = " *** FDR ***"
            elif row['p_bayes'] < stat_thresholds['nominal']:
                sig_flag = " ** NOMINAL **"
            elif row['p_bayes'] < stat_thresholds['suggestive']:
                sig_flag = " * SUGGESTIVE *"
                
            print(f"{row['node_label'][:45]:45} | "
                  f"N={row['n_species']:3d} | "
                  f"Effect={row['mean_effect']:6.3f} | "
                  f"p={row['p_bayes']:8.2e}{sig_flag}")
        
        # Calculate genomic inflation factor
        p_vals = results_df['p_bayes'].values
        chi2_stats = stats.chi2.ppf(1 - p_vals, df=1)
        lambda_gc = np.median(chi2_stats) / stats.chi2.ppf(0.5, df=1)
        
        print(f"\nDiagnostic Information:")
        print(f"Genomic inflation factor (λ): {lambda_gc:.3f}")
        if lambda_gc > 1.1:
            print("  Warning: λ > 1.1 suggests possible population stratification or model misspecification")
        elif lambda_gc < 0.9:
            print("  Note: λ < 0.9 suggests possible overcorrection or conservative model")
        else:
            print("  λ is in acceptable range (0.9-1.1)")
        
        # Decision framework
        print("\n" + "="*80)
        print("DECISION FRAMEWORK FOR FOLLOW-UP")
        print("="*80)
        
        def categorize_result(row):
            if row['p_bayes'] < stat_thresholds['bonferroni']:
                return "genome_wide_significant"
            elif row['fdr_significant']:
                return "fdr_significant"  
            elif row['p_bayes'] < stat_thresholds['nominal']:
                return "nominally_significant"
            elif row['p_bayes'] < stat_thresholds['suggestive']:
                return "suggestive"
            else:
                return "non_significant"
        
        results_df['significance_category'] = results_df.apply(categorize_result, axis=1)
        
        # Priority levels
        priority_1 = results_df[results_df['significance_category'] == 'genome_wide_significant']
        priority_2 = results_df[results_df['significance_category'] == 'fdr_significant']
        priority_3 = results_df[results_df['significance_category'] == 'nominally_significant']
        
        if len(priority_1) > 0:
            print(f"\n🎯 PRIORITY 1: Genome-wide significant nodes ({len(priority_1)} nodes)")
            print("   → IMMEDIATE FOLLOW-UP: Deep dive analysis, biological interpretation")
            for _, row in priority_1.iterrows():
                print(f"     • {row['node_label']} (p={row['p_bayes']:.2e}, N={row['n_species']})")
        
        if len(priority_2) > 0:
            print(f"\n🔍 PRIORITY 2: FDR significant nodes ({len(priority_2)} nodes)")
            print("   → STRONG FOLLOW-UP: Detailed analysis, replicate in other gene families")
            for _, row in priority_2.head(5).iterrows():
                print(f"     • {row['node_label']} (p={row['p_bayes']:.2e}, N={row['n_species']})")
        
        if len(priority_3) > 0:
            print(f"\n📊 PRIORITY 3: Nominally significant nodes ({len(priority_3)} nodes)")
            print("   → MODERATE FOLLOW-UP: Consider in aggregate analyses, look for patterns")
        
        # Final recommendation
        if len(priority_1) > 0 or len(priority_2) > 0:
            print("\n✅ RECOMMENDATION: CONTINUE testing - found significant associations!")
        elif len(priority_3) > 0:
            print("\n⚠️  RECOMMENDATION: PROCEED CAUTIOUSLY")
        else:
            print("\n❌ RECOMMENDATION: CONSIDER STOPPING")
        
        # Save results
        results_df.to_csv('script_results.csv', index=False)
        print(f"\nResults saved to script_results.csv ({len(results_df)} nodes tested)")
        
    else:
        print("No results to analyze")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()