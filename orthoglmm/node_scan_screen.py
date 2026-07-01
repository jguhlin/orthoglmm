"""Candidate screening helpers for internal-node scans."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from orthoglmm.node_scan_types import NodeCandidate, NodeScanConfig


def _raw_abs_score(y: np.ndarray, mask: np.ndarray) -> float:
    mask = mask.astype(bool)
    n1 = int(mask.sum())
    n0 = int(mask.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.0
    y1 = y[mask]
    y0 = y[~mask]
    p1 = float(np.mean(y1))
    p0 = float(np.mean(y0))
    p = (p1 * n1 + p0 * n0) / float(n1 + n0)
    denom = max(p * (1.0 - p) * (1.0 / n1 + 1.0 / n0), 1e-12)
    return float(abs((p1 - p0) / np.sqrt(denom)))


def prune_redundant_candidates(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    *,
    similarity: float,
) -> list[NodeCandidate]:
    similarity = float(similarity)
    if similarity <= 0.0 or similarity > 1.0 or len(candidates) <= 1:
        return candidates
    order = sorted(
        range(len(candidates)),
        key=lambda i: _raw_abs_score(y_subset, candidates[i].mask),
        reverse=True,
    )
    kept: list[int] = []
    for idx in order:
        mask = candidates[idx].mask
        redundant = False
        for kept_idx in kept:
            other = candidates[kept_idx].mask
            same = float(np.mean(mask == other))
            if same >= similarity:
                redundant = True
                break
        if not redundant:
            kept.append(idx)
    kept_set = set(kept)
    return [cand for i, cand in enumerate(candidates) if i in kept_set]


def _raw_prefilter_candidates(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> list[NodeCandidate]:
    if not candidates:
        return []
    scored = [(cand, _raw_abs_score(y_subset, cand.mask)) for cand in candidates]
    min_score = float(config.node_prefilter_min_abs_score or 0.0)
    if min_score > 0.0:
        scored = [(cand, score) for cand, score in scored if score >= min_score]
    topk = int(config.node_prefilter_topk or 0)
    if topk > 0 and len(scored) > topk:
        scored.sort(key=lambda item: item[1], reverse=True)
        scored = scored[:topk]
    return [cand for cand, _score in scored]


_JAX_SCREEN_FN = None
_CLADE_BLOCK_CACHE: dict[
    tuple[str, int | None, int, tuple[str, ...]], list[list[int]]
] = {}


def _next_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _get_jax_screen_fn():
    """Lazily build the JAX screen function so importing this module stays JAX-free."""

    global _JAX_SCREEN_FN
    if _JAX_SCREEN_FN is not None:
        return _JAX_SCREEN_FN

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    @jax.jit
    def _screen(z_matrix, y, active, ridge_lambda, irls_steps):
        # z_matrix is (n_species, n_nodes_padded); all node columns are binary.
        z = z_matrix
        y_col = y[:, None]
        beta0 = jnp.zeros((z.shape[1],), dtype=jnp.float64)
        beta1 = jnp.zeros((z.shape[1],), dtype=jnp.float64)

        def body_fn(_i, state):
            b0, b1 = state
            eta = jnp.clip(b0[None, :] + z * b1[None, :], -30.0, 30.0)
            p = jax.nn.sigmoid(eta)
            w = jnp.clip(p * (1.0 - p), 1e-8, 0.25)
            r = y_col - p
            h00 = jnp.sum(w, axis=0)
            h01 = jnp.sum(w * z, axis=0)
            h11 = jnp.sum(w * z * z, axis=0) + ridge_lambda
            g0 = jnp.sum(r, axis=0)
            g1 = jnp.sum(r * z, axis=0) - ridge_lambda * b1
            det = jnp.maximum(h00 * h11 - h01 * h01, 1e-12)
            step0 = (h11 * g0 - h01 * g1) / det
            step1 = (-h01 * g0 + h00 * g1) / det
            return b0 + step0, b1 + step1

        beta0, beta1 = jax.lax.fori_loop(0, irls_steps, body_fn, (beta0, beta1))
        eta = jnp.clip(beta0[None, :] + z * beta1[None, :], -30.0, 30.0)
        p = jax.nn.sigmoid(eta)
        w = jnp.clip(p * (1.0 - p), 1e-8, 0.25)
        h00 = jnp.sum(w, axis=0)
        h01 = jnp.sum(w * z, axis=0)
        h11 = jnp.sum(w * z * z, axis=0) + ridge_lambda
        det = jnp.maximum(h00 * h11 - h01 * h01, 1e-12)
        se = jnp.sqrt(jnp.maximum(h00 / det, 1e-12))
        z_score = beta1 / se
        beta1 = jnp.where(active, beta1, jnp.nan)
        se = jnp.where(active, se, jnp.nan)
        z_score = jnp.where(active, z_score, jnp.nan)
        return beta1, se, z_score

    _JAX_SCREEN_FN = _screen
    return _JAX_SCREEN_FN


def jax_ridge_screen_nodes(
    z_matrix: np.ndarray,
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen many binary node masks with batched logistic ridge IRLS."""

    if z_matrix.ndim != 2:
        raise ValueError("z_matrix must be 2-D")
    n_nodes = int(z_matrix.shape[1])
    if n_nodes == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )
    pad_nodes = int(config.node_screen_pad_nodes or 0)
    if pad_nodes <= 0:
        pad_nodes = _next_power_of_two(n_nodes)
    if pad_nodes < n_nodes:
        pad_nodes = _next_power_of_two(n_nodes)

    z = np.asarray(z_matrix, dtype=float)
    if pad_nodes > n_nodes:
        z = np.pad(
            z, ((0, 0), (0, pad_nodes - n_nodes)), mode="constant", constant_values=0.0
        )
    active = np.zeros((pad_nodes,), dtype=bool)
    active[:n_nodes] = True

    import jax.numpy as jnp

    fn = _get_jax_screen_fn()
    beta, se, z_score = fn(
        jnp.asarray(z, dtype=jnp.float64),
        jnp.asarray(np.asarray(y_subset, dtype=float), dtype=jnp.float64),
        jnp.asarray(active),
        float(config.node_screen_ridge_lambda),
        int(config.node_screen_irls_steps),
    )
    return (
        np.asarray(beta[:n_nodes]),
        np.asarray(se[:n_nodes]),
        np.asarray(z_score[:n_nodes]),
    )


def select_candidates_with_screen(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> tuple[list[NodeCandidate], dict[int, dict], int]:
    """Apply raw prefilter, node-screen backend, and redundancy pruning."""

    raw_selected = _raw_prefilter_candidates(candidates, y_subset, config)
    if not raw_selected:
        return [], {}, 0

    backend = str(config.node_screen_backend or "none").lower()
    if backend == "none":
        selected, screen_meta = _none_screen_selection(raw_selected)
    elif backend == "jax-ridge":
        selected, screen_meta = _jax_ridge_screen_selection(
            raw_selected, y_subset, config
        )
    else:
        raise ValueError(
            f"Unsupported node_screen_backend: {config.node_screen_backend}"
        )

    return (
        prune_redundant_candidates(
            selected,
            y_subset,
            similarity=float(config.node_prune_similarity),
        ),
        screen_meta,
        len(raw_selected),
    )


def _none_screen_selection(
    candidates: list[NodeCandidate],
) -> tuple[list[NodeCandidate], dict[int, dict]]:
    screen_meta: dict[int, dict] = {}
    for rank, cand in enumerate(candidates, start=1):
        screen_meta[cand.node_id] = {
            "screen_beta": float("nan"),
            "screen_se": float("nan"),
            "screen_z": float("nan"),
            "screen_rank": rank,
            "screen_selected": True,
        }
    return candidates, screen_meta


def _finite_float(value: float) -> float:
    return float(value) if np.isfinite(value) else float("nan")


def _screen_meta_row(
    *,
    idx: int,
    rank: int,
    selected_indices: set[int],
    beta: np.ndarray,
    se: np.ndarray,
    z_score: np.ndarray,
) -> dict:
    return {
        "screen_beta": _finite_float(beta[idx]),
        "screen_se": _finite_float(se[idx]),
        "screen_z": _finite_float(z_score[idx]),
        "screen_rank": rank,
        "screen_selected": idx in selected_indices,
    }


def _jax_ridge_screen_selection(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> tuple[list[NodeCandidate], dict[int, dict]]:
    z_matrix = np.column_stack([cand.mask.astype(float) for cand in candidates])
    beta, se, z_score = jax_ridge_screen_nodes(z_matrix, y_subset, config)
    order = np.argsort(-np.nan_to_num(np.abs(z_score), nan=-np.inf))
    topk = int(config.node_screen_topk or 0)
    if topk > 0:
        order = order[:topk]
    selected_indices = {int(i) for i in order if np.isfinite(z_score[int(i)])}
    screen_meta = {
        candidates[int(idx)].node_id: _screen_meta_row(
            idx=int(idx),
            rank=rank,
            selected_indices=selected_indices,
            beta=beta,
            se=se,
            z_score=z_score,
        )
        for rank, idx in enumerate(order, start=1)
    }
    selected = [
        candidates[i] for i in range(len(candidates)) if i in selected_indices
    ]
    return selected, screen_meta


def select_candidate_subset(
    candidates: list[NodeCandidate],
    y_subset: np.ndarray,
    config: NodeScanConfig,
) -> list[NodeCandidate]:
    """Apply the calibrated candidate-selection rule used by observed/null scans."""

    selected, _meta, _n_screened = select_candidates_with_screen(
        candidates, y_subset, config
    )
    return selected
