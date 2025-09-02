import argparse
import os
import sys
import json
import warnings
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

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def _ensure_finite(name, array):
    """Raise a ``ValueError`` if ``array`` contains NaN or infinite values."""
    arr = jnp.asarray(array)
    if not bool(jnp.isfinite(arr).all()):
        raise ValueError(f"{name} contains NaN or infinite values")

# Allow this script to be executed directly or as a module
if __package__ is None or __package__ == "":
    parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, parent)
    from orthoglmm.reconciliation import reconcile_and_count_events
else:
    from .reconciliation import reconcile_and_count_events


def load_data(species_list_file, cov_matrix_file, phenotype_file, phenotype_column):
    """Loads all the necessary data for the analysis."""
    species_list = np.loadtxt(species_list_file, dtype=str).tolist()
    n_species = len(species_list)
    P_reg = jnp.array(np.loadtxt(cov_matrix_file))
    _ensure_finite("covariance matrix", P_reg)
    if P_reg.shape[0] != n_species:
        raise ValueError(
            "Mismatch between species list and covariance matrix dimensions."
        )

    # Check for positive definiteness
    try:
        eigvals = jnp.linalg.eigvalsh(P_reg)
        if jnp.any(eigvals <= 0):
            warnings.warn(
                f"Covariance matrix from {cov_matrix_file} is not positive definite. Smallest eigenvalue: {jnp.min(eigvals)}",
                UserWarning,
            )
    except jnp.linalg.LinAlgError:
        warnings.warn(
            f"Could not compute eigenvalues for covariance matrix from {cov_matrix_file}. It may be ill-conditioned.",
            UserWarning,
        )

    pheno_df = pd.read_csv(phenotype_file, sep="\t")
    pheno_df.columns = pheno_df.columns.str.strip()

    def to_binary(x):
        val = str(x).strip().lower()
        if val in ["yes", "eusocial", "1", "1.0", "true"]:
            return 1
        return 0

    pheno_df["pheno_binary"] = pheno_df[phenotype_column].apply(to_binary)
    pheno_df_aligned = pheno_df.set_index("Species").reindex(species_list)
    if pheno_df_aligned["pheno_binary"].isnull().any():
        pheno_df_aligned["pheno_binary"] = pheno_df_aligned["pheno_binary"].fillna(0)
    y_phenotype = jnp.array(pheno_df_aligned["pheno_binary"].values, dtype=jnp.int32)
    _ensure_finite("phenotype vector", y_phenotype)
    return species_list, P_reg, y_phenotype


def get_species_for_node(node):
    """Helper to get cleaned species names from a node's leaves."""
    if not node:
        return []

    def clean_leaf_name(leaf_name):
        name_part = leaf_name.split("|")[0]
        name_parts = name_part.split("_")
        if len(name_parts) >= 2:
            return f"{name_parts[0]}_{name_parts[1]}"
        return name_part

    return [clean_leaf_name(leaf.name) for leaf in node.get_leaves()]


def generate_predictors_from_tree(gene_tree, species_list):
    """Generates presence/absence and copy number vectors from a gene tree."""
    species_in_tree = get_species_for_node(gene_tree)
    species_counts = Counter(species_in_tree)
    x_presence = jnp.array(
        [1 if sp in species_counts else 0 for sp in species_list], dtype=jnp.int32
    )
    x_copynumber = jnp.array(
        [species_counts.get(sp, 0) for sp in species_list], dtype=jnp.int32
    )
    return x_presence, x_copynumber


def generate_reconciliation_predictors(species_tree_file, gene_tree_file, species_list):
    """Generates duplication and loss count vectors from reconciliation."""
    events = reconcile_and_count_events(species_tree_file, gene_tree_file, quiet=True)
    if not events:
        return None, None
    x_duplications = jnp.array(
        [events.get(sp, {}).get("duplications", 0) for sp in species_list],
        dtype=jnp.int32,
    )
    x_losses = jnp.array(
        [events.get(sp, {}).get("losses", 0) for sp in species_list], dtype=jnp.int32
    )
    return x_duplications, x_losses


def run_svi(model, *args, num_steps=2000, window=50, tol=1e-3):
    """Helper function to run SVI inference and track convergence metrics."""
    guide = AutoNormal(model)
    optimizer = numpyro.optim.Adam(step_size=0.01)
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
    svi_result = svi.run(random.PRNGKey(0), num_steps, *args, progress_bar=False)

    losses = np.array(svi_result.losses)
    # Guard against numerical issues in the ELBO trajectory, which often stem from
    # invalid input data. Fail fast so the caller can address the underlying problem.
    if not np.isfinite(losses).all():
        raise ValueError(
            "Non-finite values encountered in ELBO trajectory; check data and priors for numerical issues."
        )
    final_elbo = float(losses[-1])

    stabilization_iter = None
    if len(losses) >= window:
        for i in range(window, len(losses)):
            improvement = losses[i - window] - losses[i]
            if improvement < tol:
                stabilization_iter = i
                break
        stalled = (losses[-window] - losses[-1]) < tol
    else:
        stalled = False

    if stalled:
        warnings.warn(
            f"ELBO did not improve more than {tol} over the last {window} steps",
            UserWarning,
        )

    convergence_info = {
        "elbo_trajectory": losses.tolist(),
        "stabilization_iter": stabilization_iter,
        "stalled": stalled,
    }

    posterior_samples = Predictive(
        guide, params=svi_result.params, num_samples=5000, return_sites=None
    )(random.PRNGKey(1), *args)
    return posterior_samples, final_elbo, convergence_info


# --- Model Definitions ---


def gene_model_logistic(y_gene, x_pheno, P_reg):
    """Models gene presence (y_gene) as a function of a phenotype (x_pheno)."""
    n_species = y_gene.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 2.5))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    phylo_cov = phylo_var * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects = numpyro.sample(
        "phylo_effects", dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov)
    )
    mu = intercept + x_pheno * beta_pheno + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_gene)


def gene_model_poisson(y_counts, x_pheno, P_reg):
    """Models gene counts (y_counts) as a function of a phenotype (x_pheno)."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 2.5))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    phylo_cov = phylo_var * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects = numpyro.sample(
        "phylo_effects", dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov)
    )
    log_rate = intercept + x_pheno * beta_pheno + phylo_effects
    rate = jnp.exp(log_rate)
    numpyro.sample("y", dist.Poisson(rate), obs=y_counts)


def phenotype_model_logistic(y_pheno, x_gene, P_reg):
    """Models a phenotype (y_pheno) as a function of a gene predictor (x_gene)."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene = numpyro.sample("beta_gene", dist.Normal(0, 2.5))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    phylo_cov = phylo_var * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects = numpyro.sample(
        "phylo_effects", dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov)
    )
    mu = intercept + x_gene * beta_gene + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def pmm_logistic_random_slope(y_pheno, x_gene, P_reg):
    """Bayesian PMM with phylogenetic random slopes for a binary outcome."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene_mean = numpyro.sample("beta_gene_mean", dist.Normal(0, 2.5))
    phylo_var_intercept = numpyro.sample("phylo_var_intercept", dist.HalfCauchy(1.0))
    phylo_cov_intercept = phylo_var_intercept * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects_intercept = numpyro.sample(
        "phylo_effects_intercept",
        dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov_intercept),
    )
    phylo_var_slope = numpyro.sample("phylo_var_slope", dist.HalfCauchy(1.0))
    phylo_cov_slope = phylo_var_slope * P_reg + 1e-6 * jnp.eye(n_species)
    phylo_effects_slope = numpyro.sample(
        "phylo_effects_slope",
        dist.MultivariateNormal(jnp.zeros(n_species), phylo_cov_slope),
    )
    beta_gene_per_species = beta_gene_mean + phylo_effects_slope
    mu = intercept + x_gene * beta_gene_per_species + phylo_effects_intercept
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def main():
    parser = argparse.ArgumentParser(
        description="Run phylogenetic analysis for a single orthogroup."
    )
    parser.add_argument(
        "--orthogroup_id", required=True, help="ID of the orthogroup to process."
    )
    parser.add_argument(
        "--gene_tree_dir",
        default="./data",
        help="Directory containing gene tree files.",
    )
    parser.add_argument(
        "--species_list",
        default="species_names_new.txt",
        help="Path to the species list file.",
    )
    parser.add_argument(
        "--cov_matrix",
        default="covariance_matrix_new_regularized.txt",
        help="Path to the covariance matrix.",
    )
    parser.add_argument(
        "--phenotype_file", required=True, help="Path to the phenotype file."
    )
    parser.add_argument(
        "--phenotype_column",
        required=True,
        help="Name of the phenotype column to test.",
    )
    parser.add_argument(
        "--species_tree",
        default="SpeciesTree.tre",
        help="Path to the species tree file.",
    )
    parser.add_argument(
        "--run-node-tests",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable iterative testing of internal gene tree nodes.",
    )
    parser.add_argument(
        "--min_clade_size",
        type=int,
        default=10,
        help="Minimum number of species for a clade to be tested.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to write JSON results (default: <orthogroup_id>.json)",
    )
    args = parser.parse_args()

    output_file = args.output_file or f"{args.orthogroup_id}.json"

    species_list, P_reg, y_phenotype = load_data(
        args.species_list, args.cov_matrix, args.phenotype_file, args.phenotype_column
    )

    gene_tree_file = os.path.join(args.gene_tree_dir, f"{args.orthogroup_id}_tree.txt")
    try:
        gene_tree = Tree(gene_tree_file, format=1)
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error loading gene tree: {e}",
        }
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(0)

    x_presence, x_copynumber = generate_predictors_from_tree(gene_tree, species_list)
    _ensure_finite("gene presence vector", x_presence)
    _ensure_finite("gene copy number vector", x_copynumber)
    x_duplications, x_losses = generate_reconciliation_predictors(
        args.species_tree, gene_tree_file, species_list
    )
    if x_duplications is not None:
        _ensure_finite("duplication counts", x_duplications)
    if x_losses is not None:
        _ensure_finite("loss counts", x_losses)

    if x_presence is None or jnp.sum(x_presence) == 0:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": "No species with gene present in tree.",
        }
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(0)

    results = {"orthogroup_id": args.orthogroup_id}

    # --- Enrichment Tests (gene ~ phenotype) ---
    try:
        posterior_pa, final_elbo_pa, conv_pa = run_svi(
            gene_model_logistic, x_presence, y_phenotype.astype(jnp.float32), P_reg
        )
        results["pa_enrichment_effect"] = float(jnp.mean(posterior_pa["beta_pheno"]))
        results["pa_enrichment_ci_low"], results["pa_enrichment_ci_high"] = (
            jnp.percentile(posterior_pa["beta_pheno"], jnp.array([2.5, 97.5]))
        )
        results["pa_enrichment_phylo_var"] = float(jnp.mean(posterior_pa["phylo_var"]))
        results["pa_enrichment_final_elbo"] = final_elbo_pa
        results["pa_enrichment_convergence"] = conv_pa
    except Exception as e:
        results["pa_enrichment_error"] = str(e)

    try:
        posterior_cn, final_elbo_cn, conv_cn = run_svi(
            gene_model_poisson, x_copynumber, y_phenotype.astype(jnp.float32), P_reg
        )
        results["cn_enrichment_effect"] = float(jnp.mean(posterior_cn["beta_pheno"]))
        results["cn_enrichment_ci_low"], results["cn_enrichment_ci_high"] = (
            jnp.percentile(posterior_cn["beta_pheno"], jnp.array([2.5, 97.5]))
        )
        results["cn_enrichment_phylo_var"] = float(jnp.mean(posterior_cn["phylo_var"]))
        results["cn_enrichment_final_elbo"] = final_elbo_cn
        results["cn_enrichment_convergence"] = conv_cn
    except Exception as e:
        results["cn_enrichment_error"] = str(e)

    if x_duplications is not None and jnp.sum(x_duplications) > 0:
        try:
            posterior_dup, final_elbo_dup, conv_dup = run_svi(
                gene_model_poisson,
                x_duplications,
                y_phenotype.astype(jnp.float32),
                P_reg,
            )
            results["dup_enrichment_effect"] = float(
                jnp.mean(posterior_dup["beta_pheno"])
            )
            results["dup_enrichment_ci_low"], results["dup_enrichment_ci_high"] = (
                jnp.percentile(posterior_dup["beta_pheno"], jnp.array([2.5, 97.5]))
            )
            results["dup_enrichment_phylo_var"] = float(
                jnp.mean(posterior_dup["phylo_var"])
            )
            results["dup_enrichment_final_elbo"] = final_elbo_dup
            results["dup_enrichment_convergence"] = conv_dup
        except Exception as e:
            results["dup_enrichment_error"] = str(e)

    if x_losses is not None and jnp.sum(x_losses) > 0:
        try:
            posterior_loss, final_elbo_loss, conv_loss = run_svi(
                gene_model_poisson, x_losses, y_phenotype.astype(jnp.float32), P_reg
            )
            results["loss_enrichment_effect"] = float(
                jnp.mean(posterior_loss["beta_pheno"])
            )
            results["loss_enrichment_ci_low"], results["loss_enrichment_ci_high"] = (
                jnp.percentile(posterior_loss["beta_pheno"], jnp.array([2.5, 97.5]))
            )
            results["loss_enrichment_phylo_var"] = float(
                jnp.mean(posterior_loss["phylo_var"])
            )
            results["loss_enrichment_final_elbo"] = final_elbo_loss
            results["loss_enrichment_convergence"] = conv_loss
        except Exception as e:
            results["loss_enrichment_error"] = str(e)

    # --- Gene Effect Tests (phenotype ~ gene) ---
    try:
        posterior_rs, final_elbo_rs, conv_rs = run_svi(
            pmm_logistic_random_slope, y_phenotype, x_presence, P_reg
        )
        results["pa_rs_effect"] = float(jnp.mean(posterior_rs["beta_gene_mean"]))
        results["pa_rs_ci_low"], results["pa_rs_ci_high"] = jnp.percentile(
            posterior_rs["beta_gene_mean"], jnp.array([2.5, 97.5])
        )
        results["pa_rs_slope_variance"] = float(
            jnp.mean(posterior_rs["phylo_var_slope"])
        )
        results["pa_rs_intercept_variance"] = float(
            jnp.mean(posterior_rs["phylo_var_intercept"])
        )
        results["pa_rs_final_elbo"] = final_elbo_rs
        results["pa_rs_convergence"] = conv_rs
    except Exception as e:
        results["pa_rs_error"] = str(e)

    if args.run_node_tests:
        results["node_tests"] = []
        species_list_np = np.array(species_list)
        has_gene_indices = np.where(x_presence == 1)[0]

        if len(has_gene_indices) < args.min_clade_size * 2:
            results["node_tests_error"] = (
                "Not enough species with the gene to run node tests."
            )
        else:
            y_subset = y_phenotype[has_gene_indices]
            P_subset = P_reg[has_gene_indices][:, has_gene_indices]
            species_subset = species_list_np[has_gene_indices]

            node_count = 0
            for node in gene_tree.traverse():
                if not node.is_leaf():
                    node_count += 1
                    clade_species = get_species_for_node(node)
                    n_in_clade = len(clade_species)

                    if (
                        n_in_clade >= args.min_clade_size
                        and n_in_clade < len(species_subset) - args.min_clade_size
                    ):
                        clade_membership = jnp.array(
                            [1 if sp in clade_species else 0 for sp in species_subset],
                            dtype=jnp.int32,
                        )

                        node_test_result = {
                            "node_id": node_count,
                            "n_in_clade": n_in_clade,
                        }
                        try:
                            posterior_node, final_elbo_node, conv_node = run_svi(
                                phenotype_model_logistic,
                                y_subset,
                                clade_membership,
                                P_subset,
                            )
                            node_test_result["clade_effect"] = float(
                                jnp.mean(posterior_node["beta_gene"])
                            )
                            (
                                node_test_result["clade_ci_low"],
                                node_test_result["clade_ci_high"],
                            ) = jnp.percentile(
                                posterior_node["beta_gene"], jnp.array([2.5, 97.5])
                            )
                            node_test_result["clade_phylo_var"] = float(
                                jnp.mean(posterior_node["phylo_var"])
                            )
                            node_test_result["clade_final_elbo"] = final_elbo_node
                            node_test_result["convergence"] = conv_node
                        except Exception as e:
                            node_test_result["error"] = str(e)
                        results["node_tests"].append(node_test_result)

    with open(output_file, "w") as fh:
        json.dump(results, fh, default=float)


if __name__ == "__main__":
    main()
