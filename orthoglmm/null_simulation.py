"""Null phenotype simulation helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import random as jrandom

from orthoglmm.null_covariance import build_null_covariance


def _jax_covariance_dtype():
    return jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32


def simulate_lambda_nulls(
    key: jrandom.PRNGKey, n_sims: int, cov_matrix: np.ndarray, lambda_val: float
) -> jnp.ndarray:
    """Simulate MVN(0, V_lambda) phenotypes using JAX for speed."""

    cov = build_null_covariance(cov_matrix, lambda_val, jitter=1e-6)
    cov_jax = jnp.asarray(cov, dtype=_jax_covariance_dtype())
    chol = jnp.linalg.cholesky(cov_jax)
    n_species = cov_jax.shape[0]
    draws = jrandom.normal(key, (n_species, n_sims))
    return chol @ draws


def is_binary_trait(trait: np.ndarray) -> bool:
    """Return True when finite trait values are exactly binary 0/1."""

    y = np.asarray(trait, dtype=float).reshape(-1)
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return False
    values = set(np.unique(finite).tolist())
    return values.issubset({0.0, 1.0}) and len(values) <= 2


def simulate_liability_threshold_nulls(
    observed_trait: np.ndarray,
    phylo_cov: np.ndarray,
    lambda_val: float,
    n_sims: int,
    rng: np.random.Generator,
    *,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Draw binary liability-threshold null phenotypes."""

    y = np.asarray(observed_trait, dtype=float).reshape(-1)
    if not is_binary_trait(y):
        raise ValueError("Liability-threshold nulls require a binary 0/1 phenotype")
    n_cases = int(np.sum(y > 0.5))
    n = y.size
    if n_cases <= 0 or n_cases >= n:
        raise ValueError(
            "Liability-threshold nulls require at least one case and one control"
        )
    if n_sims <= 0:
        return np.empty((0, n), dtype=float)

    cov = build_null_covariance(phylo_cov, lambda_val, jitter=jitter)
    chol = np.linalg.cholesky(cov)
    latent = rng.standard_normal((int(n_sims), n)) @ chol.T
    out = np.zeros_like(latent, dtype=float)
    top_idx = np.argpartition(latent, kth=n - n_cases, axis=1)[:, -n_cases:]
    rows = np.arange(latent.shape[0])[:, None]
    out[rows, top_idx] = 1.0
    return out


def simulate_rank_matched_nulls(
    observed_trait: np.ndarray,
    phylo_cov: np.ndarray,
    lambda_val: float,
    n_sims: int,
    rng: np.random.Generator,
    *,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Draw rank-matched Pagel null phenotypes preserving observed values."""

    y = np.asarray(observed_trait, dtype=float).reshape(-1)
    if not np.all(np.isfinite(y)):
        raise ValueError("Rank-matched nulls require finite observed phenotype values")
    n = y.size
    if n_sims <= 0:
        return np.empty((0, n), dtype=float)

    cov = build_null_covariance(phylo_cov, lambda_val, jitter=jitter)
    chol = np.linalg.cholesky(cov)
    latent = rng.standard_normal((int(n_sims), n)) @ chol.T
    sorted_values = np.sort(y)
    out = np.empty_like(latent, dtype=float)
    order = np.argsort(latent, axis=1)
    rows = np.arange(latent.shape[0])[:, None]
    out[rows, order] = sorted_values
    return out
