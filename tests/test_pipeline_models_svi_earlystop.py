import numpy as np
import jax.numpy as jnp
from jax import random

from orthoglmm.pipeline_models import run_svi, gene_model_logistic


def _base_data(n=8):
    x = jnp.linspace(-1, 1, n)
    y = jnp.array([0, 1] * (n // 2) + ([0] if n % 2 else []), dtype=float)
    L = jnp.eye(n)
    return y, x, L


def test_run_svi_early_stop_smoke():
    y, x, L = _base_data(8)
    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=60,
        step_size=0.01,
        posterior_samples=100,
        enable_early_stop=True,
        min_steps=10,
        window=5,
        tol=1e-2,
        return_sites=["beta_pheno"],
        rng_key_init=random.PRNGKey(20),
        rng_key_predictive=random.PRNGKey(21),
    )

    assert "beta_pheno" in posterior
    assert posterior["beta_pheno"].shape[0] == 100
    assert "elbo_trajectory" in info
    assert "steps_run" in info
    assert info["steps_run"] <= 60
    assert np.isfinite(elbo) or np.isnan(elbo)


def test_run_svi_return_sites_none_returns_dict():
    y, x, L = _base_data(8)
    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=30,
        step_size=0.01,
        posterior_samples=50,
        enable_early_stop=False,
        return_sites=None,
        rng_key_init=random.PRNGKey(22),
        rng_key_predictive=random.PRNGKey(23),
    )

    assert isinstance(posterior, dict)
    assert "final_loss" in info
    assert np.isfinite(elbo) or np.isnan(elbo)
