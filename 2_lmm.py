# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: default
#     language: python
#     name: python3
# ---

# %%
import os

import jax
import numpyro

print(f"JAX Device Count: {jax.local_device_count()}, CPU Count: {os.cpu_count()}")
_default_num_chains = max(2, jax.local_device_count(), os.cpu_count())
numpyro.set_host_device_count(_default_num_chains)
print(
    f"Using {jax.local_device_count()} devices, setting default number of chains to {_default_num_chains}"
)

# %matplotlib inline

from functools import partial
from typing import Dict, List, Optional, Tuple

import arviz as az
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size, gelman_rubin
from numpyro.handlers import reparam
from numpyro.infer import MCMC, NUTS, SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, AutoNormal
from numpyro.infer.reparam import LocScaleReparam
from numpyro.optim import Adam


# %%
@partial(jax.jit, static_argnames=("near_pd", "eps"))
def _preprocess(
    X: jnp.ndarray,
    y: jnp.ndarray,
    P: jnp.ndarray,
    near_pd: bool = False,
    eps: float = 1e-4,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict]:
    """
    Validate inputs, standardize X/y, and produce a PD, correlation-scaled kinship Cholesky.

    - Initial eigen-adjustment or jitter for PD.
    - Correlation-scale and final jitter to ensure PD.
    """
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
    try:
        L = jnp.linalg.cholesky(P_final)
    except jnp.linalg.LinAlgError as e:
        print("Cholesky decomposition failed:", e)
        eigvals_final = jnp.linalg.eigvalsh(P_final)
        print(f"Final eigenvalues: {eigvals_final}")
        raise ValueError(
            "Final Cholesky contains NaN or Inf; please increase eps or inspect P."
        )

    stats = {"X_means": X_means, "X_stds": X_stds, "y_mean": y_mean}
    return X_std, y_ctr, L, stats


# %%
def fit_mixed_model(
    y: jnp.ndarray,
    P: jnp.ndarray,
    X_cov: Optional[jnp.ndarray] = None,
    outcome: str = "logistic",
    use_horseshoe: bool = True,
    slab_scale: float = 1.0,
    vc_prior: str = "hc",
    vc_scale: float = 1.0,
    method: str = "SVI",
    num_draws: int = 1000,
    svi_steps: int = 2000,
    warmup_steps: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
    optimizer: Optional[Adam] = None,
    learning_rate: float = 1e-4,
) -> Dict[str, any]:
    """
    Fit a (G)LMM with kinship random effect.

    Returns dict with:
      - samples: posterior samples
      - idata: ArviZ InferenceData or None
      - stats: preprocessing info
      - method: 'SVI' or 'MCMC'
      - diagnostics: ELBO trace or ESS/R-hat/accept_rate
    """
    # Prepare data
    y = jnp.asarray(y)
    n = y.shape[0]
    P = jnp.asarray(P)
    X_cov = jnp.ones((n, 1)) if X_cov is None else jnp.asarray(X_cov)

    # Assert L diagonal is 1
    if not jnp.allclose(jnp.diag(P), 1.0):
        raise ValueError(
            "Phylogenetic relationship matrix P must have 1 on the diagonal."
        )

    # RNG key
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    # Preprocess
    X_std, y_ctr, L, stats = _preprocess(X_cov, y, P, near_pd=True, eps=1e-6)
    stats["outcome"] = outcome
    y_in = y if outcome in ("logistic", "categorical") else y_ctr

    # Model definition
    def model_fn(y, X, L):
        n, p = X.shape
        # Fixed effects
        if use_horseshoe:
            tau = numpyro.sample("tau", dist.HalfCauchy(1.0))
            lam = numpyro.sample("lambda", dist.HalfCauchy(1.0).expand([p]).to_event(1))
            lam_tilde = jnp.sqrt(
                (slab_scale**2 * lam * 2) / (slab_scale**2 + tau**2 * lam * 2)
            )
            with numpyro.plate("betas", p):
                beta = numpyro.sample("beta_cov", dist.Normal(0.0, tau * lam_tilde))
        else:
            beta = numpyro.sample(
                "beta_cov", dist.Normal(0.0, 10.0).expand([p]).to_event(1)
            )

        # Genetic variance component
        if vc_prior == "hc":
            raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(vc_scale))
            sig_g = jax.nn.softplus(raw_sig_g)
        else:
            log_sig_g = numpyro.sample("log_sigma_g", dist.Normal(0.0, vc_scale))
            sig_g = jnp.exp(log_sig_g)
        numpyro.deterministic("sigma_g", sig_g)

        # Random effect
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)

        # Linear predictor & likelihood
        eta = jnp.dot(X, beta) + u

        numpyro.deterministic("eta", eta)
        if outcome == "logistic":
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
        elif outcome == "categorical":
            k = int(jnp.max(y)) + 1
            if eta.ndim == 1:
                eta = jnp.tile(eta[:, None], (1, k))
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Categorical(logits=eta), obs=y)
        else:
            raw_sig_e = numpyro.sample("raw_sigma_e", dist.HalfCauchy(1.0))
            sig_e = jax.nn.softplus(raw_sig_e)
            numpyro.deterministic("sigma_e", sig_e)
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Normal(eta, sig_e), obs=y)

    # Non-centered reparameterization
    model_fn = reparam(model_fn, {"u": LocScaleReparam(centered=False)})
    guide = (
        AutoNormal(model_fn)
        if X_cov.shape[1] == 1
        else AutoLowRankMultivariateNormal(model_fn)
    )

    idata = None
    diagnostics = {}

    if method.upper() == "SVI":
        optim = optimizer or Adam(learning_rate)
        svi = SVI(model_fn, guide, optim, Trace_ELBO())
        svi_res = svi.run(rng_key, svi_steps, y_in, X_std, L)
        samples = Predictive(
            model_fn, guide=guide, params=svi_res.params, num_samples=num_draws
        )(rng_key, y_in, X_std, L)
        diagnostics = {"elbo_trace": jnp.array(svi_res.losses)}
    else:
        kernel = NUTS(model_fn)
        # chains = max(3, jax.local_device_count())
        # Set chains to 3
        chains = 3
        mcmc = MCMC(
            kernel,
            num_warmup=warmup_steps,
            num_samples=num_draws,
            num_chains=chains,
            # chain_method="vectorized",
        )
        mcmc.run(rng_key, y_in, X_std, L)
        samples = mcmc.get_samples()
        extra = mcmc.get_extra_fields()
        ap = extra.get("accept_prob")
        diagnostics = {
            "ess": {
                k: effective_sample_size(v)
                for k, v in mcmc.get_samples(group_by_chain=True).items()
            },
            "rhat": {
                k: gelman_rubin(v)
                for k, v in mcmc.get_samples(group_by_chain=True).items()
            },
            "accept_rate": jnp.mean(ap) if ap is not None else None,
        }
        posterior = mcmc.get_samples(group_by_chain=True)
        idata = az.from_dict(posterior=posterior)

    return {
        "samples": samples,
        "idata": idata,
        "stats": stats,
        "method": method,
        "diagnostics": diagnostics,
        "mcmc": mcmc if method.upper() == "MCMC" else None,
        "svi": svi_res if method.upper() == "SVI" else None,
        "guide": guide,
        "model_fn": model_fn,
        "rng_key": rng_key,
        "optimizer": optimizer,
        "learning_rate": learning_rate,
        "use_horseshoe": use_horseshoe,
        "slab_scale": slab_scale,
        "vc_prior": vc_prior,
        "vc_scale": vc_scale,
        "num_draws": num_draws,
        "svi_steps": svi_steps,
        "warmup_steps": warmup_steps,
        "chains": chains,
    }


# %%
def fit_mixed_model(
    y: jnp.ndarray,
    P: jnp.ndarray,
    X_cov: Optional[jnp.ndarray] = None,
    outcome: str = "logistic",
    use_horseshoe: bool = True,
    slab_scale: float = 1.0,
    vc_prior: str = "hc",
    vc_scale: float = 1.0,
    method: str = "SVI",
    num_draws: int = 1000,
    svi_steps: int = 2000,
    warmup_steps: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
    optimizer: Optional[Adam] = None,
    learning_rate: float = 1e-4,
) -> Dict[str, any]:
    """
    Fit a (G)LMM with kinship random effect.

    Returns dict with:
      - samples: posterior samples
      - idata: ArviZ InferenceData or None
      - stats: preprocessing info
      - method: 'SVI' or 'MCMC'
      - diagnostics: ELBO trace or ESS/R-hat/accept_rate
    """
    # Prepare data
    y = jnp.asarray(y)
    n = y.shape[0]
    P = jnp.asarray(P)
    X_cov = jnp.ones((n, 1)) if X_cov is None else jnp.asarray(X_cov)

    # Assert L diagonal is 1
    if not jnp.allclose(jnp.diag(P), 1.0):
        raise ValueError(
            "Phylogenetic relationship matrix P must have 1 on the diagonal."
        )

    # RNG key
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    # Preprocess
    X_std, y_ctr, L, stats = _preprocess(X_cov, y, P, near_pd=True, eps=1e-6)
    stats["outcome"] = outcome
    y_in = y if outcome in ("logistic", "categorical") else y_ctr

    # Model definition
    def model_fn(y, X, L):
        n, p = X.shape
        # Fixed effects
        if use_horseshoe:
            tau = numpyro.sample("tau", dist.HalfCauchy(1.0))
            lam = numpyro.sample("lambda", dist.HalfCauchy(1.0).expand([p]).to_event(1))
            lam_tilde = jnp.sqrt((slab_scale**2) / (slab_scale**2 + tau**2 * lam**2))
            with numpyro.plate("betas", p):
                beta = numpyro.sample("beta_cov", dist.Normal(0.0, tau * lam_tilde))
        else:
            beta = numpyro.sample(
                "beta_cov", dist.Normal(0.0, 10.0).expand([p]).to_event(1)
            )

        # Genetic variance component
        if vc_prior == "hc":
            raw_sig_g = numpyro.sample("raw_sigma_g", dist.HalfCauchy(vc_scale))
            sig_g = jax.nn.softplus(raw_sig_g)
        else:
            log_sig_g = numpyro.sample("log_sigma_g", dist.Normal(0.0, vc_scale))
            sig_g = jnp.exp(log_sig_g)
        numpyro.deterministic("sigma_g", sig_g)

        # Random effect
        eps = numpyro.sample("eps", dist.Normal(0.0, 1.0).expand([n]).to_event(1))
        u = sig_g * (L @ eps)
        numpyro.deterministic("u", u)

        # Linear predictor & likelihood
        eta = jnp.dot(X, beta) + u

        numpyro.deterministic("eta", eta)
        if outcome == "logistic":
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Bernoulli(logits=eta), obs=y)
        elif outcome == "categorical":
            k = int(jnp.max(y)) + 1
            if eta.ndim == 1:
                eta = jnp.tile(eta[:, None], (1, k))
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Categorical(logits=eta), obs=y)
        else:
            raw_sig_e = numpyro.sample("raw_sigma_e", dist.HalfCauchy(1.0))
            sig_e = jax.nn.softplus(raw_sig_e)
            numpyro.deterministic("sigma_e", sig_e)
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Normal(eta, sig_e), obs=y)

    # Non-centered reparameterization
    model_fn = reparam(model_fn, {"u": LocScaleReparam(centered=False)})
    guide = (
        AutoNormal(model_fn)
        if X_cov.shape[1] == 1
        else AutoLowRankMultivariateNormal(model_fn)
    )

    idata = None
    diagnostics = {}

    if method.upper() == "SVI":
        optim = optimizer or Adam(learning_rate)
        svi = SVI(model_fn, guide, optim, Trace_ELBO())
        svi_res = svi.run(rng_key, svi_steps, y_in, X_std, L)
        samples = Predictive(
            model_fn, guide=guide, params=svi_res.params, num_samples=num_draws
        )(rng_key, y_in, X_std, L)
        diagnostics = {"elbo_trace": jnp.array(svi_res.losses)}
    else:
        kernel = NUTS(model_fn)
        chains = max(3, jax.local_device_count())
        # chains = max(2, jax.local_device_count(), os.cpu_count())
        mcmc = MCMC(
            kernel,
            num_warmup=warmup_steps,
            num_samples=num_draws,
            num_chains=chains,
            # chain_method="vectorized",
        )
        mcmc.run(rng_key, y_in, X_std, L)
        samples = mcmc.get_samples()
        extra = mcmc.get_extra_fields()
        ap = extra.get("accept_prob")
        diagnostics = {
            "ess": {
                k: effective_sample_size(v)
                for k, v in mcmc.get_samples(group_by_chain=True).items()
            },
            "rhat": {
                k: gelman_rubin(v)
                for k, v in mcmc.get_samples(group_by_chain=True).items()
            },
            "accept_rate": jnp.mean(ap) if ap is not None else None,
        }
        posterior = mcmc.get_samples(group_by_chain=True)
        idata = az.from_dict(posterior=posterior)

    return {
        "samples": samples,
        "idata": idata,
        "stats": stats,
        "method": method,
        "diagnostics": diagnostics,
    }


# %%
# Read species_names.txt
def read_species_names(file_path: str) -> List[str]:
    species_names = []
    with open(file_path, "r") as f:
        for line in f:
            species = line.strip()
            if species:
                species_names.append(species)
    return species_names


species = read_species_names("species_names.txt")

from typing import List, Tuple

# %%
import dendropy
import numpy as np
import pandas as pd


def tree_to_branch_matrix(
    tree_file: str, species: List[str]
) -> Tuple[np.ndarray, List[str]]:
    """
    Builds a branch membership matrix for internal (non-tip) clades only.
    Returns:
      - matrix: shape (n_species, n_internal_branches), with 0/1 indicating membership
      - labels: list of length n_internal_branches, human-readable clade labels
    """
    # Load tree and prepare species lookup
    tree = dendropy.Tree.get(path=tree_file, schema="newick")
    species_to_index = {sp: idx for idx, sp in enumerate(species)}
    n = len(species)

    # Collect columns and labels
    cols = []
    labels = []

    for edge in tree.edges():
        node = edge.head_node
        # skip the "edge" above the root or tip branches
        if node is None or node.is_leaf():
            continue

        # Gather descendant leaves
        leaves = node.leaf_nodes()
        # Only include internal branches with multiple descendants
        if len(leaves) <= 1:
            continue

        # Create a presence vector for this clade
        vec = np.zeros(n, dtype=int)
        # Build a concise label from up to 3 descendant names
        desc = []
        for leaf in leaves[:3]:
            lbl = leaf.taxon.label.split("|")[0]
            lbl = " ".join(lbl.split()[:-1]).replace(" ", "_")
            desc.append(lbl)
        label = f"clade:{'+'.join(desc)}"

        # Fill the vector
        for leaf in leaves:
            raw = leaf.taxon.label.split("|")[0]
            name = " ".join(raw.split()[:-1]).replace(" ", "_")
            idx = species_to_index.get(name)
            if idx is not None:
                vec[idx] = 1
        # Only keep if at least two species are present
        if vec.sum() > 1:
            cols.append(vec)
            labels.append(label)

    # Stack into matrix
    if cols:
        matrix = np.column_stack(cols)
    else:
        matrix = np.zeros((n, 0), dtype=int)

    return matrix, labels


# usage
branch_matrix, branch_labels = tree_to_branch_matrix("OG0002328_tree.txt", species)
# branch_matrix = tree_to_branch_matrix("random_tree.txt", species)
print("Total 1’s in T:", branch_matrix.sum())

labels_df = pd.DataFrame(
    {"branch_idx": list(range(len(branch_labels))), "label": branch_labels}
)

# %%
branch_matrix

# %%
# Are some all 0's or all 1's? On columns


def check_branch_matrix(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    all_zero_cols = np.all(matrix == 0, axis=0)
    all_one_cols = np.all(matrix == 1, axis=0)

    zero_indices = np.where(all_zero_cols)[0]
    one_indices = np.where(all_one_cols)[0]

    return zero_indices, one_indices


zero_indices, one_indices = check_branch_matrix(branch_matrix)
print(f"Rows with all zeros: {zero_indices}")
print(f"Rows with all ones: {one_indices}")

# %%
import matplotlib.pyplot as plt

# Create the grid plot
plt.figure(figsize=(10, 10))
plt.imshow(branch_matrix, cmap="Greys", aspect="auto")
plt.xlabel("Branches")
plt.ylabel("Species")
plt.title("Species Presence in Branches")
plt.show()


# %%
# Remove where all columns are 0
def remove_zero_columns(matrix: np.ndarray) -> np.ndarray:
    """
    Remove columns that are all zeros from the matrix.
    """
    return matrix[:, ~np.all(matrix == 0, axis=0)]


branch_matrix_subset = remove_zero_columns(branch_matrix)

import pandas as pd

# %%
# Real data
import polars as pl

phenos = pl.read_csv("GC_master.csv", separator="\t")
phenos.head()

species_names = np.loadtxt("species_names.txt", dtype=str)
# Convert to polars DataFrame

y_eusocial = []

for x in species_names:
    row = phenos.filter(pl.col("Species ") == x).select(pl.all())
    if row["Eusocial"][0] == "No":
        y_eusocial.append(0)
    elif row["Eusocial"][0] == "Yes":
        y_eusocial.append(1)
    else:
        raise ValueError(f"Unknown value in 'Eusocial' column for species {x}")

len(y_eusocial)

# %%
# Load up P matrix from "covariance_matrix.txt"
P = np.loadtxt("covariance_matrix.txt")


# Does P have any NaN or Inf values?
def check_nan_inf(matrix: np.ndarray) -> bool:
    return np.isnan(matrix).any() or np.isinf(matrix).any()


if check_nan_inf(P):
    raise ValueError(
        "Covariance matrix P contains NaN or Inf values. Please check the input data."
    )


# Min and max of P
def min_max(matrix: np.ndarray) -> Tuple[float, float]:
    return np.min(matrix), np.max(matrix)


min_val, max_val = min_max(P)
print(f"Covariance matrix P min: {min_val}, max: {max_val}")

# %%
# Test only the root branch (presence/absence of eusociality)
X_cov = branch_matrix[:, 0:1]  # Only the first branch

# Fit the model (need to rename)

og_fit = fit_mixed_model(
    y=y_eusocial,
    P=P,
    X_cov=X_cov,
    outcome="logistic",
    use_horseshoe=True,
    slab_scale=1.0,
    vc_prior="hc",
    vc_scale=1.0,
    method="MCMC",
    num_draws=5000,
    svi_steps=5000,
    warmup_steps=1000,
    rng_key=jax.random.PRNGKey(0),
)

# %%
# pull out the posterior draws for your single covariate
root_draws = og_fit["samples"]["beta_cov"][:, 0]

# compute posterior mean and 95% credible interval
mean = root_draws.mean()
lci, uci = np.percentile(root_draws, [2.5, 97.5])

print(f"Posterior for β_root (log‐odds of OG presence → eusociality):")
print(f"  mean = {mean:.3f}")
print(f"  95% CI = [{lci:.3f}, {uci:.3f}]")

# exponentiate to get an odds-ratio and its CI
or_mean = np.exp(mean)
or_lci, or_uci = np.exp([lci, uci])
print(f"\nOdds‐ratio = {or_mean:.2f}, 95% CI = [{or_lci:.2f}, {or_uci:.2f}]")

root_draws = og_fit["samples"]["beta_cov"][:, 0]
p_pos = np.mean(root_draws > 0)
print(f"P(β_root > 0) = {p_pos:.2f}")

# %%
print(az.summary(og_fit["idata"], var_names=["beta_cov"]))


# %%
# Calculate how much the root branch explains the variance
def calculate_explained_variance(
    samples: Dict[str, jnp.ndarray], P: jnp.ndarray
) -> float:
    # Extract the variance component for the root branch
    sigma_g_samples = samples["samples"]["sigma_g"]
    beta_cov_samples = samples["samples"]["beta_cov"]

    # Calculate the variance explained by the root branch
    root_branch_variance = jnp.var(
        beta_cov_samples[:, 0]
    )  # First column corresponds to the root branch
    total_variance = jnp.var(sigma_g_samples)

    explained_variance = root_branch_variance / (root_branch_variance + total_variance)
    return explained_variance


explained_variance = calculate_explained_variance(og_fit, P)
print(f"Explained variance by the root branch: {explained_variance:.4f}")

# %%
# Drop the root branch and fit the model again
X_cov = branch_matrix[:, 1:]  # All branches except the first one

# Drop all rows where the root branch is 0 (thus not having any other branch memberships)
non_root_indices = jnp.where(branch_matrix[:, 0] == 1)[0]

# Filter y_eusocial and P based on non_root_indices
y_eusocial_subset = jnp.array(y_eusocial)[non_root_indices]
P_subset = P[non_root_indices][:, non_root_indices]  # Filter P matrix
# Filter X_cov based on non_root_indices
X_cov_subset = X_cov[non_root_indices, :]  # Filter X_cov matrix
print(f"Filtered P shape: {P_subset.shape}")
print(f"Matrix Rank: {jnp.linalg.matrix_rank(P_subset)}")
# Check if P is still positive definite
if jnp.linalg.matrix_rank(P_subset) < P_subset.shape[0]:
    raise ValueError("Filtered P matrix is not full rank, cannot proceed.")
# Check for NaN/Inf in P after filtering
if jnp.isnan(P_subset).any() or jnp.isinf(P_subset).any():
    raise ValueError(f"P contains NaNs/Infs after filtering: {P_subset}")
# Check the shape of the filtered matrices
print(f"Filtered P shape: {P_subset.shape}")
# Check the shape of the filtered X_cov
print(f"Filtered X_cov shape: {X_cov_subset.shape}")
# Check the length of y_eusocial
print(f"Length of y_eusocial: {len(y_eusocial_subset)}")
# Check if the filtered X_cov has at least one column
if X_cov_subset.shape[1] == 0:
    raise ValueError("Filtered X_cov has no columns, cannot proceed.")


# Fit the model (need to rename)

og_fit = fit_mixed_model(
    y=y_eusocial_subset,
    P=P_subset,
    X_cov=X_cov_subset,
    outcome="logistic",
    use_horseshoe=True,
    slab_scale=1.0,
    vc_prior="hc",
    vc_scale=1.0,
    method="MCMC",
    # svi_steps=50000,
    num_draws=100_000,
    warmup_steps=15_000,
    rng_key=jax.random.PRNGKey(0),
)

# %%
# Assuming `mcmc` is your MCMC object and `posterior` is the samples
mcmc = og_fit["mcmc"]
posterior = mcmc.get_samples(group_by_chain=True)
idata = az.from_dict(posterior=posterior)

# Check R-hat
rhat = az.rhat(idata)
print(rhat)

# Check ESS
ess = az.ess(idata)
print(ess)

# Plot trace plots
az.plot_trace(idata)

# %%
import arviz as az

# Assuming `idata` is your ArviZ InferenceData object
rhat = az.rhat(idata)
print(rhat)

ess = az.ess(idata)
print(ess)

az.plot_trace(idata)

# %%
# 1) Extract the posterior draws for each branch effect
#    (og_fit['samples']['beta_cov'] is shape [n_draws, n_branches])
beta_draws = og_fit["samples"]["beta_cov"]  # numpy array, float32

# 2) Compute summary statistics per branch
means = beta_draws.mean(axis=0)
lci = np.percentile(beta_draws, 2.5, axis=0)
uci = np.percentile(beta_draws, 97.5, axis=0)
p_pos = (beta_draws > 0).mean(axis=0)  # P(β > 0)
p_neg = (beta_draws < 0).mean(axis=0)  # P(β < 0)

# 3) Build a DataFrame so you can sort/filter easily
df = pd.DataFrame(
    {
        "branch_idx": np.arange(beta_draws.shape[1]),
        "mean": means,
        "2.5%": lci,
        "97.5%": uci,
        "P(>0)": p_pos,
        "P(<0)": p_neg,
    }
)

# 4) Flag “strong” signals, e.g. P(>0)>0.95 or P(<0)>0.95
df["signal"] = np.where(
    df["P(>0)"] > 0.95, "positive", np.where(df["P(<0)"] > 0.95, "negative", "none")
)

# 5) Inspect the strongest hits
hits = df[df["signal"] != "none"].sort_values(by="P(>0)", ascending=False)
print("Branches with strong posterior support:")
print(hits)

# %%
print(az.summary(og_fit["idata"], var_names=["beta_cov"]))

# %%
summary = az.summary(og_fit["idata"], var_names=["beta_cov"])
beta_samples = (
    og_fit["idata"].posterior["beta_cov"].stack(sample=("chain", "draw")).values
)

# Compute posterior probability for β > 0
p_pos = (beta_samples > 0).mean(axis=1)
summary["P(β>0)"] = p_pos

# Flag strong signals (e.g. P > 0.95 or P < 0.05)
summary["signal"] = np.where(
    p_pos > 0.95, "positive", np.where(p_pos < 0.05, "negative", "none")
)

# View top hits
summary_sorted = summary.sort_values(by="P(β>0)", ascending=False)
print(summary_sorted.head(10))  # top positively associated branches
print(summary_sorted.tail(10))  # top negatively associated branches

# %%
import matplotlib.pyplot as plt

top_n = 30  # show top 30 by |mean|
plot_df = summary.copy()
plot_df["abs_mean"] = plot_df["mean"].abs()
plot_df = plot_df.sort_values(by="abs_mean", ascending=False).head(top_n)

plt.figure(figsize=(10, 6))
plt.errorbar(
    x=plot_df["mean"],
    y=plot_df.index,
    xerr=[plot_df["mean"] - plot_df["hdi_3%"], plot_df["hdi_97%"] - plot_df["mean"]],
    fmt="o",
    color="black",
    ecolor="gray",
    alpha=0.7,
)
plt.axvline(0, linestyle="--", color="red", lw=1)
plt.title("Top Branch Effects ± 94% HDI")
plt.xlabel("β (log-odds effect)")
plt.tight_layout()
plt.show()

# %%
summary = az.summary(og_fit["idata"], var_names=["beta_cov"])
summary["branch_label"] = branch_labels[: summary.shape[0]]
summary.set_index("branch_label", inplace=True)
summary.sort_values(by="mean", ascending=False).head(10)

# %%

# %%
