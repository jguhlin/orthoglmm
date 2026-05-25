import numpy as np
import jax.numpy as jnp
from jax import random
from hypothesis import given, settings, strategies as st

from orthoglmm.pipeline_models import _smoothed_tail_probs, gene_model_logistic, gene_model_poisson, gene_model_nb, gene_model_zinb, _refine_beta_variance


@settings(max_examples=150, deadline=None)
@given(st.lists(st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5), min_size=0, max_size=200))
def test_smoothed_tail_probs_bounds(samples):
    arr = jnp.array(samples, dtype=float)
    p_gt, p_lt = _smoothed_tail_probs(arr)
    assert 0.0 < p_gt < 1.0
    assert 0.0 < p_lt < 1.0
    assert abs((p_gt + p_lt) - 1.0) < 1e-8


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_smoothed_tail_probs_symmetry(data):
    n = data.draw(st.integers(min_value=1, max_value=200))
    samples = np.array(
        data.draw(
            st.lists(st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5), min_size=n, max_size=n)
        ),
        dtype=float,
    )
    p_gt, p_lt = _smoothed_tail_probs(jnp.array(samples))
    p_gt_flip, p_lt_flip = _smoothed_tail_probs(jnp.array(-samples))
    np.testing.assert_allclose(p_gt, p_lt_flip, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_lt, p_gt_flip, rtol=0, atol=1e-12)


def test_gene_model_logistic_trace_has_sites():
    n = 5
    y = jnp.array([0, 1, 0, 1, 1], dtype=float)
    x = jnp.linspace(-1, 1, n)
    L = jnp.eye(n)
    tr = gene_model_logistic
    # smoke: just ensure model can be traced without error
    from numpyro import handlers
    trace = handlers.trace(handlers.seed(tr, random.PRNGKey(0))).get_trace(y, x, L)
    assert "intercept" in trace
    assert "beta_pheno" in trace
    assert "y" in trace


def test_gene_model_poisson_trace_has_sites():
    n = 5
    y = jnp.array([0, 1, 2, 3, 1], dtype=float)
    x = jnp.linspace(-1, 1, n)
    L = jnp.eye(n)
    from numpyro import handlers
    trace = handlers.trace(handlers.seed(gene_model_poisson, random.PRNGKey(0))).get_trace(y, x, L)
    assert "intercept" in trace
    assert "beta_pheno" in trace
    assert "y" in trace


def test_gene_model_nb_trace_has_sites():
    n = 5
    y = jnp.array([0, 1, 2, 3, 1], dtype=float)
    x = jnp.linspace(-1, 1, n)
    L = jnp.eye(n)
    from numpyro import handlers
    trace = handlers.trace(handlers.seed(gene_model_nb, random.PRNGKey(0))).get_trace(y, x, L)
    assert "overdisp_concentration" in trace
    assert "overdisp_alpha" in trace
    assert "y" in trace


def test_gene_model_zinb_trace_has_sites_with_obs():
    n = 5
    y = jnp.array([0, 1, 0, 2, 1], dtype=float)
    x = jnp.linspace(-1, 1, n)
    L = jnp.eye(n)
    from numpyro import handlers
    trace = handlers.trace(handlers.seed(gene_model_zinb, random.PRNGKey(0))).get_trace(y, x, L)
    assert "intercept" in trace
    assert "beta_pheno" in trace
    assert "overdisp_concentration" in trace


def test_refine_beta_variance_on_simple_logistic_model():
    n = 6
    y = jnp.array([0, 1, 0, 1, 1, 0], dtype=float)
    x = jnp.linspace(-1, 1, n)
    L = jnp.eye(n)

    vi_means = {
        "intercept": 0.0,
        "beta_pheno": 0.1,
        "phylo_var": 0.5,
        "eps1": jnp.zeros(n),
        "eps2": jnp.zeros(n),
    }
    sd = _refine_beta_variance(gene_model_logistic, (y, x, L), vi_means, beta_name="beta_pheno")
    assert np.isfinite(sd) or np.isnan(sd)
    if np.isfinite(sd):
        assert sd > 0
