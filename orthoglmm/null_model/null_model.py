"""
Null Model Module
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import reparam
from numpyro.infer.reparam import LocScaleReparam
from numpyro.infer import SVI, MCMC, NUTS, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, AutoNormal
from numpyro.optim import Adam
from typing import Dict, Tuple, Optional
import numpy as np


def _preprocess(
    X: jnp.ndarray, y: jnp.ndarray, P: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Dict]:
    """
    Preprocess data for the null model.

    Args:
        X: Design matrix of fixed covariates
        y: Response vector
        P: Phylogenetic similarity matrix

    Returns:
        Tuple containing standardized design matrix, centered response, Cholesky factor, and stats
    """
    y_mean = jnp.mean(y)
    y_ctr = y - y_mean

    if X.shape[1] == 1 and jnp.all(X == 1.0):  # Intercept-only
        X_std = X  # leave as is
        X_means = jnp.zeros(1)
        X_stds = jnp.ones(1)
    else:
        X_means = jnp.mean(X, axis=0)
        X_centered = X - X_means
        X_stds = jnp.std(X_centered, axis=0)
        X_stds = jnp.where(X_stds > 0, X_stds, 1.0)
        X_std = X_centered / X_stds

    L = jnp.linalg.cholesky(P)
    return X_std, y_ctr, L, {"X_means": X_means, "X_stds": X_stds, "y_mean": y_mean}


def fit_null_model(
    y: jnp.ndarray,
    P: jnp.ndarray,
    X_cov: Optional[jnp.ndarray] = None,
    outcome: str = "logistic",  # logistic, gaussian, or categorical
    use_horseshoe: bool = True,
    slab_scale: float = 1.0,
    vc_prior: str = "hc",
    vc_scale: float = 1.0,
    method: str = "SVI",
    num_draws: int = 1000,
    svi_steps: int = 2000,
    rng_key: Optional[jax.random.PRNGKey] = None,
    warmup_steps: int = 500,
) -> Dict[str, any]:
    """
    Fit the baseline null model with phylogenetic random effect.

    Args:
        y: Response vector (0/1 if logistic=True, else continuous)
        P: Phylogenetic similarity (GRM) matrix
        X_cov: Design matrix of fixed covariates (include intercept)
        outcome: Type of outcome (logistic, gaussian, or categorical)
        use_horseshoe: Whether to use horseshoe prior
        slab_scale: Scale parameter for horseshoe prior
        vc_prior: Variance component prior type ("hc" or "lognormal")
        vc_scale: Scale parameter for variance component prior
        method: Inference method ("SVI" or "NUTS")
        num_draws: Number of posterior samples to draw
        svi_steps: Number of optimization steps for SVI
        rng_key: JAX random seed
        warmup_steps: Number of warmup steps for NUTS

    Returns:
        Dict containing samples, Cholesky factor, stats, method, and diagnostics
    """
    y = jnp.asarray(y)
    P = jnp.asarray(P)
    n = y.shape[0]

    if X_cov is None:
        X_cov = jnp.ones((n, 1))
    else:
        X_cov = jnp.asarray(X_cov)

    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    X_std, y_ctr, L, stats = _preprocess(X_cov, y, P)
    stats["outcome"] = outcome

    def null_model(y, X, L):
        n, p = X.shape

        # Priors for betas
        if use_horseshoe:
            β = numpyro.sample("beta", dist.Normal(0, 1).expand([p]).to_event(1))
        else:
            β = numpyro.sample("beta", dist.Normal(0, 10).expand([p]).to_event(1))

        # Phylogenetic random effect
        σ_g = numpyro.sample("sigma_g", dist.HalfCauchy(1.0))
        ε = numpyro.sample("ε", dist.Normal(0, 1).expand([n]).to_event(1))
        u = σ_g * (L @ ε)
        η = X @ β + u

        # Likelihood
        if outcome == "logistic":
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Bernoulli(logits=η), obs=y)
        elif outcome == "categorical":
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Categorical(logits=η), obs=y)
        elif outcome == "gaussian":
            raw_σ_e = numpyro.sample("raw_sigma_e", dist.HalfCauchy(1.0))
            σ_e = jax.nn.softplus(raw_σ_e)
            numpyro.deterministic("sigma_e", σ_e)
            with numpyro.plate("data", n):
                numpyro.sample("obs", dist.Normal(η, σ_e), obs=y)

    guide = (
        AutoNormal(null_model)
        if X_cov.shape[1] == 1
        else AutoLowRankMultivariateNormal(null_model, num_samples=10)
    )

    if method.upper() == "SVI":
        elbo_trace = np.empty(svi_steps, dtype=np.float32)

        svi = SVI(null_model, guide, Adam(1e-3), Trace_ELBO())
        svi_state = svi.init(rng_key, y_ctr, X_std, L)
        # Donate the state buffer to reduce peak memory during iterations
        update_fn = jax.jit(svi.update, donate_argnums=(0,))

        for step in range(svi_steps):
            svi_state, loss = update_fn(svi_state, y_ctr, X_std, L)
            # Materialize scalar loss on host to avoid holding device buffers for all steps
            elbo_trace[step] = float(loss)

        params = svi.get_params(svi_state)
        samples = Predictive(
            null_model, guide=guide, params=params, num_samples=num_draws
        )(rng_key, y_ctr, X_std, L)
        diagnostics = {"elbo_trace": jnp.array(elbo_trace)}
    else:
        mcmc = MCMC(NUTS(null_model), num_warmup=warmup_steps, num_samples=num_draws)
        mcmc.run(rng_key, y_ctr, X_std, L)
        samples = mcmc.get_samples()
        diagnostics = {
            "kernel_stats": mcmc.get_extra_fields()
        }  # includes acceptance rate, divergence

    return {
        "samples": samples,
        "L": L,
        "stats": stats,
        "method": method,
        "diagnostics": diagnostics,
    }
