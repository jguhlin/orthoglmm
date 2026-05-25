import numpy as np
import jax.numpy as jnp
from jax import random
from hypothesis import given, settings, strategies as st

from orthoglmm.pipeline_models import run_svi, gene_model_logistic


def _base_data(n=8):
    x = jnp.linspace(-1, 1, n)
    y = jnp.array([0, 1] * (n // 2) + ([0] if n % 2 else []), dtype=float)
    L = jnp.eye(n)
    return y, x, L


@settings(max_examples=10, deadline=None)
@given(st.integers(min_value=1, max_value=4))
def test_run_svi_lowrank_guide_smoke(rank):
    y, x, L = _base_data(8)
    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=30,
        step_size=0.01,
        posterior_samples=100,
        enable_early_stop=False,
        vi_guide=f"lowrank:{rank}",
        return_sites=["intercept", "beta_pheno"],
        rng_key_init=random.PRNGKey(10),
        rng_key_predictive=random.PRNGKey(11),
    )
    assert "intercept" in posterior
    assert posterior["intercept"].shape[0] == 100
    assert np.isfinite(elbo) or np.isnan(elbo)
    assert "final_loss" in info


@settings(max_examples=10, deadline=None)
@given(st.sampled_from([0.2, 0.5, 1.0]))
def test_run_svi_likelihood_power_smoke(likelihood_power):
    y, x, L = _base_data(8)
    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=30,
        step_size=0.01,
        posterior_samples=80,
        enable_early_stop=False,
        likelihood_power=likelihood_power,
        return_sites=["beta_pheno"],
        rng_key_init=random.PRNGKey(12),
        rng_key_predictive=random.PRNGKey(13),
    )
    assert "beta_pheno" in posterior
    assert posterior["beta_pheno"].shape[0] == 80
    assert "final_loss" in info


@settings(max_examples=10, deadline=None)
@given(st.floats(allow_nan=False, allow_infinity=False, min_value=0.1, max_value=0.9))
def test_run_svi_renyi_elbo_smoke(alpha):
    y, x, L = _base_data(8)
    posterior, elbo, info = run_svi(
        gene_model_logistic,
        y,
        x,
        L,
        num_steps=30,
        step_size=0.01,
        posterior_samples=80,
        enable_early_stop=False,
        elbo_name="renyi",
        elbo_alpha=float(alpha),
        return_sites=["beta_pheno"],
        rng_key_init=random.PRNGKey(14),
        rng_key_predictive=random.PRNGKey(15),
    )
    assert "beta_pheno" in posterior
    assert posterior["beta_pheno"].shape[0] == 80
    assert "final_loss" in info
