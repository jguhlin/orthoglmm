"""
Linear Mixed Model Module
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, MCMC, NUTS, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal
from numpyro.optim import Adam
from typing import Dict, Optional


def phylo_ordinal(y: jnp.ndarray, X: jnp.ndarray, L: jnp.ndarray, num_cats: int):
    """
    Phylogenetic ordinal model.

    Args:
        y: Response vector
        X: Design matrix
        L: Cholesky factor of the phylogenetic matrix
        num_cats: Number of categories
    """
    n, p = X.shape

    # Priors for betas
    β = numpyro.sample("beta", dist.Normal(0, 1).expand([p]).to_event(1))

    # Phylogenetic random effect
    σ_g = numpyro.sample("sigma_g", dist.HalfCauchy(1.0))
    ε = numpyro.sample("ε", dist.Normal(0, 1).expand([n]).to_event(1))
    u = σ_g * (L @ ε)
    z = X @ β + u  # latent liability

    # Ordered cutpoints
    θ_unconstrained = numpyro.param("cutpoints_unconstrained", jnp.arange(num_cats - 1))
    cutpoints = jnp.cumsum(jnp.exp(θ_unconstrained))

    # Likelihood
    numpyro.sample("obs", dist.OrderedLogistic(z, cutpoints), obs=y)


def phylo_multinomial(y: jnp.ndarray, X: jnp.ndarray, L: jnp.ndarray, K: int):
    """
    Phylogenetic multinomial model.

    Args:
        y: Response vector
        X: Design matrix
        L: Cholesky factor of the phylogenetic matrix
        K: Number of categories
    """
    n, p = X.shape

    # Priors for betas (p×(K−1) with one baseline)
    β = numpyro.sample("beta", dist.Normal(0, 1).expand([p, K - 1]).to_event(2))

    # Phylogenetic SD per category
    σ_g = numpyro.sample("sigma_g", dist.HalfCauchy(1.0).expand([K - 1]).to_event(1))

    # Phylogenetic random effects
    ε = numpyro.sample("ε", dist.Normal(0, 1).expand([n, K - 1]).to_event(2))
    u = (L @ ε) * σ_g

    # Build logits
    logits = jnp.concatenate(
        [jnp.zeros((n, 1)), X @ β + u],  # category 0 baseline  # categories 1…K−1
        axis=1,
    )

    # Likelihood
    with numpyro.plate("data", n):
        numpyro.sample("obs", dist.Categorical(logits=logits), obs=y)


def test_one_orthogroup(
    og: jnp.ndarray,
    y: jnp.ndarray,
    null_fit: Dict[str, jnp.ndarray],
    logistic: bool = True,
    method: str = "SVI",
    num_draws: int = 500,
    svi_steps: int = 1000,
    rng_key: Optional[jax.random.PRNGKey] = None,
) -> Dict[str, jnp.ndarray]:
    """
    Test one orthogroup in the model.

    Args:
        og: n-vector of orthogroup measurement
        y: binary or continuous trait
        null_fit: output of fit_null_model()
        logistic: whether to use logistic regression
        method: inference method ("SVI" or "NUTS")
        num_draws: number of posterior samples
        svi_steps: number of SVI steps
        rng_key: JAX random seed

    Returns:
        Dict containing samples
    """
    samples0 = null_fit["samples"]
    L = null_fit["L"]
    X_means, X_stds, y_mean = null_fit["stats"]

    # Standardize og
    og_ctr = og - jnp.mean(og)
    og_std = og_ctr / (jnp.std(og_ctr) + 1e-6)

    # Rebuild design matrix
    X_cov_std = (X_cov - X_means) / X_stds
    X_full = jnp.column_stack([jnp.ones_like(og), X_cov_std[:, 1:], og_std])

    # Model with extra beta_og
    def full_model(y, X, L):
        n, p = X.shape  # now p = p_cov + 1

        # Priors for betas
        with numpyro.plate("betas_full", p):
            β = numpyro.sample("beta", dist.Normal(0.0, 10.0))

        # Phylogenetic random effect
        σ_g = numpyro.sample("sigma_g", dist.HalfCauchy(1.0))
        ε = numpyro.sample("ε", dist.Normal(0, 1).expand([n]).to_event(1))
        u = σ_g * (L @ ε)

        # Likelihood
        η = X @ β + u
        if logistic:
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Bernoulli(logits=η), obs=y)
        else:
            σ_e = numpyro.sample("sigma_e", dist.HalfCauchy(1.0))
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Normal(η, σ_e), obs=y)

    guide_full = AutoLowRankMultivariateNormal(
        full_model, rank=min(10, X_full.shape[1] + X_full.shape[0])
    )

    if rng_key is None:
        rng_key = jax.random.PRNGKey(1)

    # Run SVI/NUTS
    if method.upper() == "SVI":
        svi = SVI(full_model, guide_full, Adam(1e-3), loss=Trace_ELBO())
        state = svi.init(rng_key, y - y_mean, X_full, L)
        params, _ = svi.run(rng_key, svi_steps, state, y - y_mean, X_full, L)
        samples = Predictive(guide_full, params=params, num_samples=num_draws)(
            rng_key, y - y_mean, X_full, L
        )
    else:
        mcmc = MCMC(NUTS(full_model), num_warmup=200, num_samples=num_draws)
        mcmc.run(rng_key, y - y_mean, X_full, L)
        samples = mcmc.get_samples()

    return samples
