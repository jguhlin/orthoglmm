"""Pagel-lambda covariance and likelihood helpers."""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize


def build_null_covariance(
    phylo_cov: np.ndarray, lambda_val: float, jitter: float = 1e-6
) -> np.ndarray:
    """Blend a phylogenetic covariance matrix with identity using Pagel's lambda."""

    lam = float(np.clip(lambda_val, 0.0, 1.0))
    cov = np.asarray(phylo_cov, dtype=float)
    eye = np.eye(cov.shape[0])
    return lam * cov + (1.0 - lam) * eye + jitter * eye


def lambda_loss(
    lambda_val: float, trait: np.ndarray, phylo_cov: np.ndarray, jitter: float = 1e-6
) -> float:
    """Negative log-likelihood of a trait under MVN(0, V_lambda)."""

    lam = float(np.clip(lambda_val, 0.0, 1.0))
    y = np.asarray(trait, dtype=float).reshape(-1)
    cov = build_null_covariance(phylo_cov, lam, jitter=jitter)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return math.inf
    alpha = np.linalg.solve(chol, y)
    n = y.shape[0]
    nll = 0.5 * (
        alpha @ alpha
        + 2.0 * np.sum(np.log(np.diag(chol)))
        + n * math.log(2.0 * math.pi)
    )
    return float(nll)


def estimate_pagels_lambda(
    trait: np.ndarray, phylo_cov: np.ndarray
) -> tuple[float, optimize.OptimizeResult]:
    """Estimate Pagel's lambda via bounded scalar minimization in [0, 1]."""

    result = optimize.minimize_scalar(
        lambda lam: lambda_loss(lam, trait, phylo_cov),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    lam_hat = float(np.clip(result.x if result.success else 0.0, 0.0, 1.0))
    return lam_hat, result
