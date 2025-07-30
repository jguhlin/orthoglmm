#!/usr/bin/env python3
"""
Complete Tree Testing - Test ALL internal nodes
- Reuse global null model across all gene families
- Test all internal nodes (no arbitrary limits)
- Remove FDR corrections for now
"""

import os
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpy as np
import pandas as pd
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

def fit_global_null_model_once(
    y: jnp.ndarray,
    P: jnp.ndarray,
    outcome: str = "logistic",
    method: str = "SVI",
    num_draws: int = 1000,
    svi_steps: int = 5000,
    rng_key: Optional[jax.random.PRNGKey] = None,
) -> Dict:
    """
    Fit GLOBAL null model ONCE - reuse across ALL gene families.
    This only depends on phylogenetic relationships, not gene family membership.
    """
    print("🔄 Fitting GLOBAL null model (phylogenetic effects only)...")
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
    
    print(f"   → Global null model fitted (final ELBO: {svi_res.losses[-1]:.1f})")
    print(f"   💾 This can be saved and reused for other gene families!")
    
    return {
        "samples": samples,
        "stats": stats,
        "model_fn": global_null_model,
        "guide": guide,
        "method": method,
        "L": L,
        "X_std": X_std,
        "y_processed": y_in,
        "svi_result": svi_res
    }

def build_tree_structure(tree_file: str, species: List[str]) -> Tuple[dendropy.Tree, Dict, List, np.ndarray]:
    """Build tree structure and extract ALL internal nodes."""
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
    
    print(f"Gene family spans {root_presence.sum()}/{len(species)} species ({100*root_presence.mean():.1f}%)")
    print(f"Found {len(internal_nodes)} internal nodes to test")
    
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
) -> Dict:
    """Test gene family presence vs absence across ALL species."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    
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
    
    if node_membership.sum() < 3 or node_membership.sum() > len(has_gene_indices) - 3:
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

def test_all_internal_nodes(
    internal_nodes: List,
    species_to_index: Dict[str, int],
    n_species: int,
    gene_family_presence: np.ndarray,
    y: jnp.ndarray,
    P: jnp.ndarray,
    base_rng_key: int = 200
) -> List[Dict]:
    """Test ALL internal nodes - no arbitrary limits."""
    print(f"🔍 Testing ALL {len(internal_nodes)} internal nodes...")
    print(f"    (Among {gene_family_presence.sum()} species with gene family)")
    
    results = []
    
    for i, node in enumerate(internal_nodes):
        node_vector = node_to_presence_vector(node, species_to_index, n_species)
        node_label = get_node_label(node)
        
        result = test_internal_node(
            node_vector=node_vector,
            gene_family_presence=gene_family_presence,
            y=y,
            P=P,
            node_label=node_label,
            rng_key=jax.random.PRNGKey(base_rng_key + i)
        )
        
        if "error" not in result:
            results.append(result)
            if result['p_bayes'] < 0.05:
                sig_flag = " *** SIG ***"
            elif result['p_bayes'] < 0.10:
                sig_flag = " ** SUG **"
            else:
                sig_flag = ""
            
            print(f"    {i+1:2d}/{len(internal_nodes)}: {node_label[:35]:35} | "
                  f"Effect: {result['mean_effect']:6.3f} | "
                  f"p={result['p_bayes']:.3f}{sig_flag}")
        else:
            print(f"    {i+1:2d}/{len(internal_nodes)}: {node_label[:35]:35} | SKIPPED ({result['error']})")
    
    return results

def main():
    """Main execution function."""
    print("="*80)
    print("COMPLETE TREE TESTING - ALL INTERNAL NODES")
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
    
    # Fit global null model ONCE (can reuse across ALL gene families!)
    print("\n2. Fitting global null model (REUSABLE!)...")
    global_null_fit = fit_global_null_model_once(
        y=y_eusocial,
        P=P,
        outcome="logistic",
        method="SVI",
        svi_steps=5000,
        rng_key=jax.random.PRNGKey(42)
    )
    
    # Process this gene family
    print("\n3. Processing gene family tree...")
    tree, species_to_index, internal_nodes, gene_family_presence = build_tree_structure("OG0002328_tree.txt", species)
    
    # Test root: Gene family presence vs absence
    print("\n4. Testing gene family presence vs absence...")
    root_result = test_gene_family_presence(
        gene_family_presence=gene_family_presence,
        y=y_eusocial,
        P=P,
        test_label="OG0002328_presence",
        rng_key=jax.random.PRNGKey(123)
    )
    
    print(f"\n🎯 ROOT TEST RESULTS:")
    print(f"    Gene family effect: {root_result['mean_effect']:.3f} [{root_result['ci_lower']:.3f}, {root_result['ci_upper']:.3f}]")
    print(f"    P(β > 0): {root_result['p_positive']:.3f}")
    print(f"    Bayesian p-value: {root_result['p_bayes']:.3f}")
    
    if root_result['p_bayes'] < 0.05:
        print(f"    *** SIGNIFICANT: Gene family associates with eusociality!")
    elif root_result['p_bayes'] < 0.10:
        print(f"    ** SUGGESTIVE: Weak evidence for association")
    else:
        print(f"    Non-significant: No strong evidence")
    
    # Test ALL internal nodes
    print("\n5. Testing ALL internal nodes...")
    internal_results = test_all_internal_nodes(
        internal_nodes=internal_nodes,
        species_to_index=species_to_index,
        n_species=len(species),
        gene_family_presence=gene_family_presence,
        y=y_eusocial,
        P=P,
        base_rng_key=200
    )
    
    # Summary analysis
    print("\n" + "="*80)
    print("COMPLETE RESULTS SUMMARY")
    print("="*80)
    
    print(f"\n🎯 ROOT TEST:")
    print(f"   Effect: {root_result['mean_effect']:.3f} [{root_result['ci_lower']:.3f}, {root_result['ci_upper']:.3f}]")
    print(f"   P-value: {root_result['p_bayes']:.3f}")
    
    if internal_results:
        print(f"\n🔍 INTERNAL NODE RESULTS ({len(internal_results)} tested):")
        internal_df = pd.DataFrame(internal_results)
        internal_df = internal_df.sort_values('p_bayes')
        
        # Count significance levels
        sig_nodes = internal_df[internal_df['p_bayes'] < 0.05]
        sug_nodes = internal_df[internal_df['p_bayes'] < 0.10]
        
        print(f"   Significant nodes (p < 0.05): {len(sig_nodes)}")
        print(f"   Suggestive nodes (p < 0.10): {len(sug_nodes)}")
        print(f"   Mean p-value: {internal_df['p_bayes'].mean():.3f}")
        print(f"   Min p-value: {internal_df['p_bayes'].min():.3f}")
        
        if len(sig_nodes) > 0:
            print(f"\n   🔥 TOP SIGNIFICANT NODES:")
            for i, (_, row) in enumerate(sig_nodes.head(10).iterrows()):
                print(f"     {i+1:2d}. {row['test_label'][:45]:45} | "
                      f"p={row['p_bayes']:.3f} | effect={row['mean_effect']:6.3f}")
        
        if len(sug_nodes) > len(sig_nodes):
            print(f"\n   💡 ADDITIONAL SUGGESTIVE NODES:")
            for i, (_, row) in enumerate(sug_nodes[~sug_nodes.index.isin(sig_nodes.index)].head(5).iterrows()):
                print(f"     {i+1:2d}. {row['test_label'][:45]:45} | "
                      f"p={row['p_bayes']:.3f} | effect={row['mean_effect']:6.3f}")
    
    # Final recommendation
    total_significant = len(sig_nodes) if internal_results else 0
    if root_result['p_bayes'] < 0.05:
        root_significant = 1
    else:
        root_significant = 0
    
    print(f"\n📊 OVERALL ASSESSMENT:")
    print(f"   Total significant tests: {root_significant + total_significant}")
    print(f"   - Root test: {'✅ Significant' if root_significant else '❌ Non-significant'}")
    print(f"   - Internal nodes: {total_significant}/{len(internal_results) if internal_results else 0} significant")
    
    print(f"\n📋 RECOMMENDATION:")
    if root_significant or total_significant > 0:
        print(f"   ✅ STRONG EVIDENCE: This gene family shows phylogenetic associations with eusociality")
        print(f"   → Apply same approach to other gene families")
        print(f"   → Investigate biological function of significant clades")
    else:
        print(f"   ❌ WEAK EVIDENCE: Consider testing other gene families")
    
    # Save all results
    all_results = [root_result]
    if internal_results:
        all_results.extend(internal_results)
    
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('complete_tree_results.csv', index=False)
    print(f"\n💾 Complete results saved to complete_tree_results.csv ({len(all_results)} tests)")
    
    print("\n" + "="*80)
    print("COMPLETE TREE ANALYSIS FINISHED")
    print("="*80)

if __name__ == "__main__":
    main()