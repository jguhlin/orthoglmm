import argparse
import os
import sys
import json
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
import numpy as np
import pandas as pd
from ete3 import Tree
from collections import Counter
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal

def load_data(species_list_file, cov_matrix_file, phenotype_file, phenotype_column):
    """Loads all the necessary data for the analysis."""
    # Load species list
    species_list = np.loadtxt(species_list_file, dtype=str).tolist()
    n_species = len(species_list)

    # Load covariance matrix
    P_reg = jnp.array(np.loadtxt(cov_matrix_file))

    if P_reg.shape[0] != n_species:
        raise ValueError("Mismatch between species list and covariance matrix dimensions.")

    # Load phenotype data
    pheno_df = pd.read_csv(phenotype_file, sep='\t')
    pheno_df.columns = pheno_df.columns.str.strip()
    
    def to_binary(x):
        val = str(x).strip().lower()
        if val in ['yes', 'eusocial', '1', '1.0', 'true']:
            return 1
        return 0

    pheno_df['pheno_binary'] = pheno_df[phenotype_column].apply(to_binary)
    pheno_df_aligned = pheno_df.set_index('Species').reindex(species_list)
    
    if pheno_df_aligned['pheno_binary'].isnull().any():
        pheno_df_aligned['pheno_binary'] = pheno_df_aligned['pheno_binary'].fillna(0)

    y_phenotype = jnp.array(pheno_df_aligned['pheno_binary'].values, dtype=jnp.int32)
    
    return species_list, P_reg, y_phenotype

def generate_predictors_from_tree(gene_tree, species_list):
    """Generates presence/absence and copy number vectors from a gene tree."""
    if not gene_tree:
        return None, None

    def clean_leaf_name(leaf_name):
        name_part = leaf_name.split('|')[0]
        name_parts = name_part.split('_')
        if len(name_parts) >= 2:
            return f"{name_parts[0]}_{name_parts[1]}"
        return name_part

    cleaned_leaf_names = [clean_leaf_name(leaf.name) for leaf in gene_tree.get_leaves()]
    species_counts = Counter(cleaned_leaf_names)

    x_presence = jnp.array([1 if sp in species_counts else 0 for sp in species_list], dtype=jnp.int32)
    x_copynumber = jnp.array([species_counts.get(sp, 0) for sp in species_list], dtype=jnp.int32)
    
    return x_presence, x_copynumber

def run_svi(model, *args):
    """Helper function to run SVI inference."""
    guide = AutoNormal(model)
    optimizer = numpyro.optim.Adam(step_size=0.01)
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
    svi_result = svi.run(random.PRNGKey(0), 2000, *args, progress_bar=False)
    
    posterior_samples = Predictive(
        guide, params=svi_result.params, num_samples=5000,
        return_sites=None
    )(random.PRNGKey(1), *args)
    return posterior_samples

def pmm_logistic(y, X_pred, P_reg):
    """Bayesian PMM for a binary outcome."""
    n_species = y.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene = numpyro.sample("beta_gene", dist.Normal(0, 2.5))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    
    phylo_cov = phylo_var * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects = numpyro.sample("phylo_effects",
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))
    mu = intercept + X_pred * beta_gene + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y)

def pmm_poisson(y_counts, X_pred, P_reg):
    """Bayesian PMM for a count outcome (copy number)."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_trait = numpyro.sample("beta_trait", dist.Normal(0, 2.5))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    
    phylo_cov = phylo_var * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects = numpyro.sample("phylo_effects",
                                  dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov))

    log_rate = intercept + X_pred * beta_trait + phylo_effects
    rate = jnp.exp(log_rate)
    numpyro.sample("y", dist.Poisson(rate), obs=y_counts)

def main():
    parser = argparse.ArgumentParser(description="Run phylogenetic analysis for a single orthogroup.")
    parser.add_argument("--orthogroup_id", required=True, help="ID of the orthogroup to process.")
    parser.add_argument("--gene_tree_dir", default="./data", help="Directory containing gene tree files.")
    parser.add_argument("--species_list", default="species_names_new.txt", help="Path to the species list file.")
    parser.add_argument("--cov_matrix", default="covariance_matrix_new_regularized.txt", help="Path to the covariance matrix.")
    parser.add_argument("--phenotype_file", default="GC_master.csv", help="Path to the phenotype file.")
    parser.add_argument("--phenotype_column", default="Eusocial", help="Name of the phenotype column to test.")
    
    args = parser.parse_args()

    # Load data
    species_list, P_reg, y_phenotype = load_data(
        args.species_list, args.cov_matrix, args.phenotype_file, args.phenotype_column
    )

    # Load gene tree
    gene_tree_file = os.path.join(args.gene_tree_dir, f"{args.orthogroup_id}_tree.txt")
    try:
        gene_tree = Tree(gene_tree_file, format=1)
    except Exception as e:
        # If tree is empty or invalid, exit gracefully
        print(json.dumps({"orthogroup_id": args.orthogroup_id, "error": f"Error loading gene tree: {e}"}))
        sys.exit(0)

    # Generate predictors
    x_presence, x_copynumber = generate_predictors_from_tree(gene_tree, species_list)

    if x_presence is None or jnp.sum(x_presence) == 0:
        print(json.dumps({"orthogroup_id": args.orthogroup_id, "error": "No species with gene present in tree."}))
        sys.exit(0)

    results = {"orthogroup_id": args.orthogroup_id}

    # 1. Presence/Absence Test
    try:
        posterior_pa = run_svi(pmm_logistic, y_phenotype, x_presence, P_reg)
        beta_pa = posterior_pa['beta_gene']
        mean_pa = jnp.mean(beta_pa)
        ci_pa = jnp.percentile(beta_pa, jnp.array([2.5, 97.5]))
        results["pa_effect"] = float(mean_pa)
        results["pa_ci_low"] = float(ci_pa[0])
        results["pa_ci_high"] = float(ci_pa[1])
    except Exception as e:
        results["pa_error"] = str(e)

    # 2. Copy Number Test
    try:
        posterior_cn = run_svi(pmm_poisson, x_copynumber, y_phenotype.astype(jnp.float32), P_reg)
        beta_cn = posterior_cn['beta_trait']
        mean_cn = jnp.mean(beta_cn)
        ci_cn = jnp.percentile(beta_cn, jnp.array([2.5, 97.5]))
        results["cn_effect"] = float(mean_cn)
        results["cn_ci_low"] = float(ci_cn[0])
        results["cn_ci_high"] = float(ci_cn[1])
    except Exception as e:
        results["cn_error"] = str(e)
    
    print(json.dumps(results))

if __name__ == "__main__":
    main()