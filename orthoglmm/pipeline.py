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
import dendropy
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


def load_data(
    species_list_file,
    cov_matrix_file,
    phenotype_file,
    phenotype_column,
    drop_missing_phenotypes: bool = True,
):
    """Loads all the necessary data for the analysis.

    If ``drop_missing_phenotypes`` is True, species with ambiguous/absent phenotype
    annotations are removed (and the covariance and species list are filtered to match).
    """
    species_list = np.loadtxt(species_list_file, dtype=str).tolist()
    n_species = len(species_list)
    # Load as float32 to reduce memory/compile pressure
    P_reg = jnp.array(np.loadtxt(cov_matrix_file), dtype=jnp.float32)
    # Ensure exact symmetry to avoid MVN numerical issues due to tiny asymmetries
    P_reg = 0.5 * (P_reg + P_reg.T)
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

    def to_binary_or_nan(x):
        val = str(x).strip().lower()
        pos = {"yes", "eusocial", "1", "1.0", "true"}
        neg = {"no", "solitary", "0", "0.0", "false"}
        missing = {"", "na", "nan", "none", "unknown"}
        if val in pos:
            return 1
        if val in neg:
            return 0
        if val in missing:
            return np.nan
        # Unrecognized: treat as missing to avoid biasing toward 0
        return np.nan

    pheno_df["pheno_binary"] = pheno_df[phenotype_column].apply(to_binary_or_nan)
    pheno_df_aligned = pheno_df.set_index("Species").reindex(species_list)
    mask = ~pheno_df_aligned["pheno_binary"].isna()
    if drop_missing_phenotypes:
        # Filter species list and covariance to observed phenotypes only
        kept_idx = np.where(mask.values)[0]
        if kept_idx.size == 0:
            raise ValueError("No species with non-missing phenotype after filtering.")
        species_list = [species_list[i] for i in kept_idx]
        P_reg = P_reg[jnp.array(kept_idx)][:, jnp.array(kept_idx)]
        pheno_vals = pheno_df_aligned["pheno_binary"].values[kept_idx]
    else:
        # If not dropping, impute missing with NaN sentinel and raise later if used
        pheno_vals = pheno_df_aligned["pheno_binary"].values
    y_phenotype = jnp.array(pheno_vals, dtype=jnp.int32)
    _ensure_finite("phenotype vector", y_phenotype)
    return species_list, P_reg, y_phenotype


def _leaf_label(leaf) -> str:
    # Prefer taxon label; fallback to node label
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def _iter_leaves_under(node):
    # Recursively yield leaves under a dendropy Node
    if node.is_leaf():
        yield node
    else:
        for child in node.child_node_iter():
            yield from _iter_leaves_under(child)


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

    species = []
    for leaf in _iter_leaves_under(node):
        nm = _leaf_label(leaf)
        species.append(clean_leaf_name(nm))
    return species


def generate_predictors_from_tree(gene_tree, species_list):
    """Generates presence/absence and copy number vectors from a gene tree.

    Normalizes leaf labels to Genus_species by:
    - stripping anything after '|'
    - taking only the first two underscore-separated parts
    """
    def _normalize_species_name(leaf_name: str) -> str:
        # Strategy:
        # - If a '|' is present, drop everything after it, then reduce to Genus_species.
        #   (labels with '|' usually include a short code third token that isn't in species_list.)
        # - If no '|', strip a trailing gene-id suffix like '_g12345.t1' but keep any
        #   remaining tokens (e.g., '_braker_aa') because species_list may include them.
        base = leaf_name.strip()
        if "|" in base:
            base = base.split("|")[0].strip()
            parts = [p for p in base.split("_") if p]
            if len(parts) >= 2:
                return f"{parts[0]}_{parts[1]}"
            return base
        # No pipe: remove a trailing _gNNN[.tM] pattern if present
        import re as _re
        base = _re.sub(r"_g\d+(?:\.t\d+)?$", "", base)
        return base

    species_in_tree = []
    for leaf in gene_tree.leaf_node_iter():
        nm = _leaf_label(leaf)
        species_in_tree.append(_normalize_species_name(nm))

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


def run_svi(
    model,
    *args,
    num_steps=4000,
    step_size=0.001,
    posterior_samples=5000,
    window=50,
    tol=1e-3,
    return_sites=None,
):
    """Helper function to run SVI inference and track convergence metrics."""
    guide = AutoNormal(model)
    # Use a smaller step size to improve numerical stability during SVI.
    optimizer = numpyro.optim.Adam(step_size=step_size)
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
            f"ELBO loss did not improve more than {tol} over the last {window} steps",
            UserWarning,
        )

    convergence_info = {
        "elbo_trajectory": losses.tolist(),
        "stabilization_iter": stabilization_iter,
        "stalled": stalled,
    }

    # Only materialize the sites we need to summarize to reduce memory.
    posterior_samples = Predictive(
        guide,
        params=svi_result.params,
        num_samples=posterior_samples,
        return_sites=return_sites,
    )(random.PRNGKey(1), *args)
    # Also return the final loss explicitly for clarity.
    return posterior_samples, final_elbo, {
        **convergence_info,
        "final_loss": final_elbo,
        "loss_trajectory": losses.tolist(),
    }


# --- Model Definitions ---


def gene_model_logistic(y_gene, x_pheno, L_P, jitter: float = 1e-3):
    """Models gene presence (y_gene) as a function of a phenotype (x_pheno)."""
    n_species = y_gene.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 2.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_pheno * beta_pheno + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_gene)


def gene_model_poisson(y_counts, x_pheno, L_P, jitter: float = 1e-3):
    """Models gene counts (y_counts) as a function of a phenotype (x_pheno)."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 2.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_rate = intercept + x_pheno * beta_pheno + phylo_effects
    # Clamp the log-rate to avoid exp overflow and non-finite ELBO values
    rate = jnp.exp(jnp.clip(log_rate, -20.0, 20.0))
    numpyro.sample("y", dist.Poisson(rate), obs=y_counts)


def gene_model_nb(y_counts, x_pheno, L_P, jitter: float = 1e-3):
    """Negative Binomial (Gamma-Poisson) PMM for counts with overdispersion.

    NB2 parameterization via Gamma-Poisson mixture: Var = mu + alpha * mu^2.
    """
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 2.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_mu = intercept + x_pheno * beta_pheno + phylo_effects
    mu = jnp.exp(jnp.clip(log_mu, -20.0, 20.0))
    # Overdispersion alpha (>= 0). HalfCauchy prior provides heavy tails.
    alpha = numpyro.sample("overdisp_alpha", dist.HalfCauchy(1.0))
    # Gamma-Poisson mixture: theta ~ Gamma(k, r), y ~ Poisson(theta)
    # NB2 mapping: k = 1/alpha, r = 1/(alpha * mu)
    k = 1.0 / (alpha + 1e-8)
    r = 1.0 / (alpha * mu + 1e-8)
    theta = numpyro.sample("theta", dist.Gamma(concentration=k, rate=r))
    numpyro.sample("y", dist.Poisson(theta), obs=y_counts)


def phenotype_model_logistic(y_pheno, x_gene, L_P, jitter: float = 1e-3):
    """Models a phenotype (y_pheno) as a function of a gene predictor (x_gene)."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene = numpyro.sample("beta_gene", dist.Normal(0, 2.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_gene * beta_gene + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def pmm_logistic_random_slope(y_pheno, x_gene, L_P, jitter: float = 1e-3):
    """Bayesian PMM with phylogenetic random slopes for a binary outcome."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene_mean = numpyro.sample("beta_gene_mean", dist.Normal(0, 2.0))
    phylo_var_intercept = numpyro.sample("phylo_var_intercept", dist.HalfCauchy(1.0))
    # Non-centered parameterization for intercept effect.
    eps1_i = numpyro.sample("eps1_intercept", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2_i = numpyro.sample("eps2_intercept", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects_intercept = jnp.sqrt(phylo_var_intercept + 1e-12) * (L_P @ eps1_i) + jnp.sqrt(jitter + 1e-12) * eps2_i
    phylo_var_slope = numpyro.sample("phylo_var_slope", dist.HalfCauchy(1.0))
    # Non-centered parameterization for slope effect.
    eps1_s = numpyro.sample("eps1_slope", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2_s = numpyro.sample("eps2_slope", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects_slope = jnp.sqrt(phylo_var_slope + 1e-12) * (L_P @ eps1_s) + jnp.sqrt(jitter + 1e-12) * eps2_s
    # Random-slope formulation: slope varies by species around global mean
    beta_gene_per_species = beta_gene_mean + phylo_effects_slope
    mu = intercept + x_gene * beta_gene_per_species + phylo_effects_intercept
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)

# -----------------------------------------------------------------------------
# Result helpers for clearer naming and interpretability
# -----------------------------------------------------------------------------

def _add_logistic_result(results, old_prefix, new_key, desc, posterior, beta_key, phylo_var_key, conv):
    beta = posterior[beta_key]
    mean = float(jnp.mean(beta))
    ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
    or_point = float(jnp.exp(mean))
    or_samples = jnp.exp(beta)
    or_mean = float(jnp.mean(or_samples))
    or_low, or_high = jnp.percentile(or_samples, jnp.array([2.5, 97.5]))
    phylo_var_mean = float(jnp.mean(posterior[phylo_var_key]))
    pr_gt0 = float(jnp.mean(beta > 0))
    pr_lt0 = 1.0 - pr_gt0
    bayes_two_sided = float(2 * min(pr_gt0, pr_lt0))

    # Backwards-compatible flat keys
    results[f"{old_prefix}_effect"] = mean
    results[f"{old_prefix}_ci_low"] = float(ci_low)
    results[f"{old_prefix}_ci_high"] = float(ci_high)
    results[f"{old_prefix}_phylo_var"] = phylo_var_mean
    results[f"{old_prefix}_final_elbo"] = conv.get("final_loss", None)
    results[f"{old_prefix}_convergence"] = conv

    # New structured, human-readable key
    results[new_key] = {
        "description": desc,
        "family": "logistic",
        "effect_logit": mean,
        "ci_logit": [float(ci_low), float(ci_high)],
        "odds_ratio": or_mean,
        "odds_ratio_point": or_point,
        "ci_or": [float(or_low), float(or_high)],
        "phylo_var_mean": phylo_var_mean,
        "post_pr_gt0": pr_gt0,
        "post_pr_lt0": pr_lt0,
        "bayes_two_sided": bayes_two_sided,
        "convergence": conv,
    }


def _add_poisson_result(results, old_prefix, new_key, desc, posterior, beta_key, phylo_var_key, conv, family_label: str = "poisson"):
    beta = posterior[beta_key]
    mean = float(jnp.mean(beta))
    ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
    rr_point = float(jnp.exp(mean))
    rr_samples = jnp.exp(beta)
    rr_mean = float(jnp.mean(rr_samples))
    rr_low, rr_high = jnp.percentile(rr_samples, jnp.array([2.5, 97.5]))
    phylo_var_mean = float(jnp.mean(posterior[phylo_var_key]))
    overdisp_mean = None
    if "overdisp_alpha" in posterior:
        try:
            overdisp_mean = float(jnp.mean(posterior["overdisp_alpha"]))
        except Exception:
            overdisp_mean = None
    pr_gt0 = float(jnp.mean(beta > 0))
    pr_lt0 = 1.0 - pr_gt0
    bayes_two_sided = float(2 * min(pr_gt0, pr_lt0))

    results[f"{old_prefix}_effect"] = mean
    results[f"{old_prefix}_ci_low"] = float(ci_low)
    results[f"{old_prefix}_ci_high"] = float(ci_high)
    results[f"{old_prefix}_phylo_var"] = phylo_var_mean
    results[f"{old_prefix}_final_elbo"] = conv.get("final_loss", None)
    results[f"{old_prefix}_convergence"] = conv

    results[new_key] = {
        "description": desc,
        "family": family_label,
        "effect_log_rate": mean,
        "ci_log_rate": [float(ci_low), float(ci_high)],
        "rate_ratio": rr_mean,
        "rate_ratio_point": rr_point,
        "ci_rate_ratio": [float(rr_low), float(rr_high)],
        "phylo_var_mean": phylo_var_mean,
        "overdisp_alpha_mean": overdisp_mean,
        "post_pr_gt0": pr_gt0,
        "post_pr_lt0": pr_lt0,
        "bayes_two_sided": bayes_two_sided,
        "convergence": conv,
    }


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
        "--drop-missing-phenotypes",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Drop species with ambiguous or missing phenotype annotations.",
    )
    parser.add_argument(
        "--count-family",
        choices=["poisson", "nb"],
        default="nb",
        help="Likelihood for count models: Poisson or Negative Binomial (NB2).",
    )
    parser.add_argument(
        "--svi-steps", type=int, default=4000, help="Number of SVI optimization steps."
    )
    parser.add_argument(
        "--svi-step-size", type=float, default=0.001, help="SVI optimizer step size."
    )
    parser.add_argument(
        "--mvn-jitter",
        type=float,
        default=1e-3,
        help="Diagonal jitter added to phylogenetic covariance for numerical stability.",
    )
    parser.add_argument(
        "--posterior-samples",
        type=int,
        default=2000,
        help="Number of posterior samples to draw from the variational guide.",
    )
    parser.add_argument(
        "--node-posterior-samples",
        type=int,
        default=500,
        help="Number of posterior samples for node tests (overrides --posterior-samples for node tests only).",
    )
    parser.add_argument(
        "--min_clade_size",
        type=int,
        default=10,
        help="Minimum number of species for a clade to be tested.",
    )
    parser.add_argument(
        "--max_node_tests",
        type=int,
        default=0,
        help="Optional cap on number of node tests to run (0 means no cap).",
    )
    parser.add_argument(
        "--node-early-stop",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Stop node testing early if no promising nodes are found within a patience window.",
    )
    parser.add_argument(
        "--node-early-stop-p",
        type=float,
        default=0.05,
        help="Bayesian two-sided p threshold to count a node as a 'hit' for early stopping.",
    )
    parser.add_argument(
        "--node-early-stop-patience",
        type=int,
        default=50,
        help="Number of consecutive node tests without a 'hit' before stopping early.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to write JSON results (default: <orthogroup_id>.json)",
    )
    parser.add_argument(
        "--disable-jit",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Disable JAX JIT to reduce XLA compile memory (slower but lighter).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Limit CPU threads (JAX/OMP/XLA) to reduce memory pressure (e.g., 1-4).",
    )
    args = parser.parse_args()

    output_file = args.output_file or f"{args.orthogroup_id}.json"

    # Apply low-memory runtime options BEFORE any JAX work happens.
    try:
        # Ensure we stay on CPU; avoids accidental GPU init and big allocations.
        jax.config.update("jax_platform_name", "cpu")
        # Optionally disable JIT to avoid large XLA codegen on big models.
        if args.disable_jit:
            jax.config.update("jax_disable_jit", True)
        # Optionally cap threads to avoid large parallel workspaces during compile.
        if args.threads is not None and args.threads > 0:
            os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
            os.environ.setdefault("JAX_NUM_THREADS", str(args.threads))
            # Reduce Eigen multithreading and set intra-op threads for XLA CPU
            prev = os.environ.get("XLA_FLAGS", "").strip()
            extra = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={args.threads}"
            os.environ["XLA_FLAGS"] = (prev + (" " if prev else "") + extra).strip()
        # Avoid large preallocations by the XLA Python client (mostly relevant on GPU but harmless on CPU)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    except Exception:
        # Best-effort; continue even if environment tweaking fails
        pass

    try:
        species_list, P_reg, y_phenotype = load_data(
            args.species_list,
            args.cov_matrix,
            args.phenotype_file,
            args.phenotype_column,
            drop_missing_phenotypes=args.drop_missing_phenotypes,
        )
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error loading input data: {e}",
        }
        print(
            f"[{args.orthogroup_id}] Error loading input data: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    gene_tree_file = os.path.join(args.gene_tree_dir, f"{args.orthogroup_id}_tree.txt")
    try:
        gene_tree = dendropy.Tree.get(
            path=gene_tree_file, schema="newick", preserve_underscores=True
        )
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error loading gene tree: {e}",
        }
        # Also report to stderr for visibility in logs
        print(
            f"[{args.orthogroup_id}] Error loading gene tree {gene_tree_file}: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    try:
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
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error generating predictors: {e}",
        }
        print(
            f"[{args.orthogroup_id}] Error generating predictors: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    if x_presence is None or jnp.sum(x_presence) == 0:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": "No species with gene present in tree.",
        }
        # Also report to stderr for visibility in logs
        print(
            f"[{args.orthogroup_id}] No species with gene present in tree.",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    results = {"orthogroup_id": args.orthogroup_id, "schema_version": 2}

    # Precompute Cholesky once to avoid repeated in-model decompositions
    n_species = len(species_list)
    # Add a tiny jitter for numerical stability of the Cholesky itself
    L_P = jnp.linalg.cholesky(P_reg + 1e-6 * jnp.eye(n_species, dtype=P_reg.dtype))

    # --- Enrichment Tests (gene ~ phenotype) ---
    try:
        posterior_pa, final_elbo_pa, conv_pa = run_svi(
            gene_model_logistic,
            x_presence,
            y_phenotype.astype(jnp.float32),
            L_P,
            args.mvn_jitter,
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            return_sites=["beta_pheno", "phylo_var"],
        )
        _add_logistic_result(
            results,
            old_prefix="pa_enrichment",
            new_key="gene_presence_enrichment",
            desc="Gene presence ~ phenotype (phylogenetic logistic mixed model)",
            posterior=posterior_pa,
            beta_key="beta_pheno",
            phylo_var_key="phylo_var",
            conv=conv_pa,
        )
    except Exception as e:
        results["pa_enrichment_error"] = str(e)

    try:
        count_model = gene_model_nb if args.count_family == "nb" else gene_model_poisson
        count_sites = ["beta_pheno", "phylo_var"] + (["overdisp_alpha"] if args.count_family == "nb" else [])
        posterior_cn, final_elbo_cn, conv_cn = run_svi(
            count_model,
            x_copynumber,
            y_phenotype.astype(jnp.float32),
            L_P,
            args.mvn_jitter,
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            return_sites=count_sites,
        )
        _add_poisson_result(
            results,
            old_prefix="cn_enrichment",
            new_key="gene_copynumber_enrichment",
            desc=(
                "Gene copy number ~ phenotype (phylogenetic NB PMM)"
                if args.count_family == "nb"
                else "Gene copy number ~ phenotype (phylogenetic Poisson PMM)"
            ),
            posterior=posterior_cn,
            beta_key="beta_pheno",
            phylo_var_key="phylo_var",
            conv=conv_cn,
            family_label=("nb" if args.count_family == "nb" else "poisson"),
        )
    except Exception as e:
        results["cn_enrichment_error"] = str(e)

    if x_duplications is not None and jnp.sum(x_duplications) > 0:
        try:
            count_model = gene_model_nb if args.count_family == "nb" else gene_model_poisson
            count_sites = ["beta_pheno", "phylo_var"] + (["overdisp_alpha"] if args.count_family == "nb" else [])
            posterior_dup, final_elbo_dup, conv_dup = run_svi(
                count_model,
                x_duplications,
                y_phenotype.astype(jnp.float32),
                L_P,
                args.mvn_jitter,
                num_steps=args.svi_steps,
                step_size=args.svi_step_size,
                posterior_samples=args.posterior_samples,
                return_sites=count_sites,
            )
            _add_poisson_result(
                results,
                old_prefix="dup_enrichment",
                new_key="gene_duplication_enrichment",
                desc=(
                    "Gene duplication counts ~ phenotype (phylogenetic NB PMM)"
                    if args.count_family == "nb"
                    else "Gene duplication counts ~ phenotype (phylogenetic Poisson PMM)"
                ),
                posterior=posterior_dup,
                beta_key="beta_pheno",
                phylo_var_key="phylo_var",
                conv=conv_dup,
                family_label=("nb" if args.count_family == "nb" else "poisson"),
            )
        except Exception as e:
            results["dup_enrichment_error"] = str(e)

    if x_losses is not None and jnp.sum(x_losses) > 0:
        try:
            count_model = gene_model_nb if args.count_family == "nb" else gene_model_poisson
            count_sites = ["beta_pheno", "phylo_var"] + (["overdisp_alpha"] if args.count_family == "nb" else [])
            posterior_loss, final_elbo_loss, conv_loss = run_svi(
                count_model,
                x_losses,
                y_phenotype.astype(jnp.float32),
                L_P,
                args.mvn_jitter,
                num_steps=args.svi_steps,
                step_size=args.svi_step_size,
                posterior_samples=args.posterior_samples,
                return_sites=count_sites,
            )
            _add_poisson_result(
                results,
                old_prefix="loss_enrichment",
                new_key="gene_loss_enrichment",
                desc=(
                    "Gene loss counts ~ phenotype (phylogenetic NB PMM)"
                    if args.count_family == "nb"
                    else "Gene loss counts ~ phenotype (phylogenetic Poisson PMM)"
                ),
                posterior=posterior_loss,
                beta_key="beta_pheno",
                phylo_var_key="phylo_var",
                conv=conv_loss,
                family_label=("nb" if args.count_family == "nb" else "poisson"),
            )
        except Exception as e:
            results["loss_enrichment_error"] = str(e)

    # --- Gene Effect Tests (phenotype ~ gene) ---
    try:
        posterior_rs, final_elbo_rs, conv_rs = run_svi(
            pmm_logistic_random_slope,
            y_phenotype,
            x_presence,
            P_reg,
            args.mvn_jitter,
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            return_sites=[
                "beta_gene_mean",
                "phylo_var_slope",
                "phylo_var_intercept",
            ],
        )
        # Back-compat flat keys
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
        results["pa_rs_final_elbo"] = conv_rs.get("final_loss", None)
        results["pa_rs_convergence"] = conv_rs

        # New structured, human-readable key
        beta = posterior_rs["beta_gene_mean"]
        mean = float(jnp.mean(beta))
        ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
        results["phenotype_vs_gene_random_slope"] = {
            "description": "Phenotype ~ gene presence with phylogenetic random slopes (logistic PMM)",
            "family": "logistic",
            "effect_logit": mean,
            "ci_logit": [float(ci_low), float(ci_high)],
            "slope_variance": float(jnp.mean(posterior_rs["phylo_var_slope"])),
            "intercept_variance": float(jnp.mean(posterior_rs["phylo_var_intercept"])),
            "convergence": conv_rs,
        }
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
            m_species = P_subset.shape[0]
            L_P_subset = jnp.linalg.cholesky(P_subset + 1e-6 * jnp.eye(m_species, dtype=P_subset.dtype))
            species_subset = species_list_np[has_gene_indices]

            node_count = 0
            tests_run = 0
            hits_found = 0
            no_hit_streak = 0
            for node in gene_tree.postorder_node_iter():
                if not node.is_leaf():
                    node_count += 1
                    clade_species = get_species_for_node(node)
                    n_in_clade = len(clade_species)

                    if (
                        n_in_clade >= args.min_clade_size
                        and n_in_clade < len(species_subset) - args.min_clade_size
                    ):
                        if args.max_node_tests and tests_run >= args.max_node_tests:
                            break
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
                            L_P_subset,
                            args.mvn_jitter,
                                num_steps=args.svi_steps,
                                step_size=args.svi_step_size,
                                posterior_samples=(
                                    args.node_posterior_samples or args.posterior_samples
                                ),
                                return_sites=["beta_gene", "phylo_var"],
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
                            # Add interpretability on the odds scale
                            or_point = float(jnp.exp(node_test_result["clade_effect"]))
                            or_samples = jnp.exp(posterior_node["beta_gene"])
                            or_low, or_high = jnp.percentile(
                                or_samples, jnp.array([2.5, 97.5])
                            )
                            node_test_result["clade_odds_ratio"] = float(
                                jnp.mean(or_samples)
                            )
                            node_test_result["clade_or_point"] = or_point
                            node_test_result["clade_or_ci_low"] = float(or_low)
                            node_test_result["clade_or_ci_high"] = float(or_high)
                            node_test_result["clade_phylo_var"] = float(
                                jnp.mean(posterior_node["phylo_var"])
                            )
                            pr_gt0 = float(jnp.mean(posterior_node["beta_gene"] > 0))
                            node_test_result["clade_post_pr_gt0"] = pr_gt0
                            node_test_result["clade_post_pr_lt0"] = 1.0 - pr_gt0
                            node_test_result["clade_bayes_two_sided"] = float(
                                2 * min(pr_gt0, 1.0 - pr_gt0)
                            )
                            node_test_result["clade_final_elbo"] = final_elbo_node
                            node_test_result["convergence"] = conv_node
                        except Exception as e:
                            node_test_result["error"] = str(e)
                        results["node_tests"].append(node_test_result)
                        tests_run += 1

                        # Early-stop bookkeeping
                        p_two_sided = node_test_result.get("clade_bayes_two_sided")
                        if p_two_sided is not None and p_two_sided < args.node_early_stop_p:
                            hits_found += 1
                            no_hit_streak = 0
                        else:
                            no_hit_streak += 1

                        if (
                            args.node_early_stop
                            and args.node_early_stop_patience > 0
                            and no_hit_streak >= args.node_early_stop_patience
                        ):
                            results["node_tests_early_stopped"] = True
                            results["node_tests_hits"] = hits_found
                            results["node_tests_run"] = tests_run
                            results["node_tests_early_stop_params"] = {
                                "p_threshold": args.node_early_stop_p,
                                "patience": args.node_early_stop_patience,
                            }
                            print(
                                f"[{args.orthogroup_id}] Early-stopped node tests after {tests_run} nodes with no hits (p < {args.node_early_stop_p}).",
                                file=sys.stderr,
                            )
                            break

    with open(output_file, "w") as fh:
        json.dump(results, fh, default=float)


if __name__ == "__main__":
    main()
