"""Shared types for internal-node enrichment scans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NodeScanConfig:
    min_clade_size: int = 3
    min_out_size: int = 10
    min_total_positives: int = 2
    node_prefilter_topk: int = 0
    node_prefilter_min_abs_score: float = 0.0
    node_screen_backend: str = "jax-ridge"
    node_screen_topk: int = 64
    node_screen_ridge_lambda: float = 1.0
    node_screen_irls_steps: int = 8
    node_screen_pad_nodes: int = 0
    node_prune_similarity: float = 0.95
    node_null_perms: int = 200
    clade_blocks: int = 16
    ridge_lambda: float = 0.05
    focal_ridge_lambda: float = 1e-4
    neff_threshold: float = 15.0
    rho_blend: float = 0.0
    pad_length: int | None = None
    node_solver_backend: str = "auto"
    node_use_firth: bool = True
    node_pql_iterations: int = 3
    node_solver_maxiter: int = 1000
    node_max_pql_dim: int = 512
    seed: int = 0
    run_stepwise: bool = True
    stepwise_alpha: float = 0.05
    max_origins: int = 3


@dataclass
class NodeCandidate:
    node_id: int
    species: tuple[str, ...]
    mask: np.ndarray
    n_in: int
    n_out: int


@dataclass
class GeneTreeScanData:
    og_id: str
    carrier_indices: np.ndarray
    carrier_species: list[str]
    y_subset: np.ndarray
    phylo_subset: np.ndarray
    covariates: np.ndarray | None
    weights: np.ndarray | None
    eligible_candidates: list[NodeCandidate]
