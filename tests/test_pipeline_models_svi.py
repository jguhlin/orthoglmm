import numpy as np
import jax.numpy as jnp
from jax import random
from hypothesis import given, settings, strategies as st

from orthoglmm.pipeline_models import run_svi, gene_model_logistic, gene_model_poisson


@settings(max_examples=20, deadline=None)
@given(st.data())
def test_run_svi_logistic_smoke(data):
    n = data.draw(st.integers(min_value=6, max_value=12))
    x = jnp.linspace(-1, 1, n)
    y = jnp.array([0, 1] * (n // 2) + ([0] if n % 2 else []), dtype=float)
    L = jnp.eye(n)

    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=40,
        step_size=0.01,
        posterior_samples=200,
        enable_early_stop=False,
        return_sites=["intercept", "beta_pheno"],
        rng_key_init=random.PRNGKey(0),
        rng_key_predictive=random.PRNGKey(1),
    )

    assert np.isfinite(elbo) or np.isnan(elbo)
    assert "intercept" in posterior
    assert "beta_pheno" in posterior
    assert posterior["intercept"].shape[0] == 200
    assert "final_loss" in info


@settings(max_examples=20, deadline=None)
@given(st.data())
def test_run_svi_poisson_smoke(data):
    n = data.draw(st.integers(min_value=6, max_value=12))
    x = jnp.linspace(-1, 1, n)
    base = [0, 1, 2, 1, 0, 3]
    y = jnp.array((base * ((n + len(base) - 1) // len(base)))[:n], dtype=float)
    L = jnp.eye(n)

    posterior, elbo, info = run_svi(
        gene_model_poisson,
        y,
        x,
        L,
        num_steps=40,
        step_size=0.01,
        posterior_samples=200,
        enable_early_stop=False,
        return_sites=["intercept", "beta_pheno"],
        rng_key_init=random.PRNGKey(2),
        rng_key_predictive=random.PRNGKey(3),
    )

    assert np.isfinite(elbo) or np.isnan(elbo)
    assert "intercept" in posterior
    assert "beta_pheno" in posterior
    assert posterior["beta_pheno"].shape[0] == 200
    assert "final_loss" in info
