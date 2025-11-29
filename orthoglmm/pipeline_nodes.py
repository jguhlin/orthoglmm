"""Worker-side helpers for node permutation tests.

Separated from the main pipeline CLI so we can import cleanly from
ProcessPool executors and keep `pipeline.py` thinner.
"""

from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp
from jax import random

from .pipeline_models import run_svi, phenotype_model_logistic, _smoothed_tail_probs


_NODE_WORKER_CTX: dict | None = None


def _node_worker_init(
    y_arr,
    L_arr,
    mvn_jitter_val,
    step_size,
    svi_steps,
    svi_min_steps,
    svi_early_stop,
    svi_window,
    svi_tol,
    grad_clip,
    threads,
    base_seed: int | None = None,
):
    """Initializer for ProcessPool workers: configure JAX CPU threads and stash arrays."""
    import os as _os
    import jax as _jax
    import jax.numpy as _jnp

    try:
        _os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
        # Enable Eigen multithreading in XLA CPU backend and set explicit thread budget
        t = int(threads) if threads and int(threads) > 0 else 1
        prev = _os.environ.get("XLA_FLAGS", "").strip()
        eigen_flags = "--xla_cpu_multi_thread_eigen=true"
        _os.environ["XLA_FLAGS"] = (prev + (" " if prev else "") + eigen_flags).strip()
        _os.environ.setdefault("OMP_NUM_THREADS", str(t))
        _os.environ.setdefault("JAX_NUM_THREADS", str(t))
        _jax.config.update("jax_platform_name", "cpu")
    except Exception:
        pass
    global _NODE_WORKER_CTX
    _NODE_WORKER_CTX = {
        "y_subset": _jnp.array(y_arr),
        "L_P_subset": _jnp.array(L_arr),
        "mvn_jitter": float(mvn_jitter_val),
        "step_size": float(step_size),
        "svi_steps": int(svi_steps),
        "svi_min_steps": int(svi_min_steps),
        "svi_early_stop": bool(svi_early_stop),
        "svi_window": int(svi_window),
        "svi_tol": float(svi_tol),
        "grad_clip": float(grad_clip),
        "base_seed": int(base_seed) if base_seed is not None else None,
    }


def _node_worker_eval(node_id: int, mask_bool: np.ndarray, init_locs: dict | None, posterior_samples: int):
    """Evaluate one node test inside a worker process.

    Returns a small JSON-serializable dict with beta stats and convergence info.
    """
    global _NODE_WORKER_CTX
    if _NODE_WORKER_CTX is None:
        return {"ok": False, "error": "worker not initialized"}
    clade = jnp.array(mask_bool.astype(np.int32))
    try:
        # Derive deterministic per-node seeds if requested
        rng_init = random.PRNGKey(0)
        rng_pred = random.PRNGKey(1)
        if _NODE_WORKER_CTX.get("base_seed") is not None:
            base = int(_NODE_WORKER_CTX["base_seed"]) ^ (node_id * 0x9E3779B1)
            rng_init = random.PRNGKey(base & 0xFFFFFFFF)
            rng_pred = random.PRNGKey((base ^ 0x85EBCA6B) & 0xFFFFFFFF)
        posterior_node, final_elbo_node, conv_node = run_svi(
            phenotype_model_logistic,
            _NODE_WORKER_CTX["y_subset"],
            clade,
            _NODE_WORKER_CTX["L_P_subset"],
            _NODE_WORKER_CTX["mvn_jitter"],
            num_steps=_NODE_WORKER_CTX["svi_steps"],
            step_size=_NODE_WORKER_CTX["step_size"],
            posterior_samples=int(posterior_samples),
            return_sites=["beta_gene", "phylo_var"],
            enable_early_stop=_NODE_WORKER_CTX["svi_early_stop"],
            window=_NODE_WORKER_CTX["svi_window"],
            tol=_NODE_WORKER_CTX["svi_tol"],
            min_steps=_NODE_WORKER_CTX["svi_min_steps"],
            grad_clip_norm=_NODE_WORKER_CTX["grad_clip"],
            init_locs=init_locs,
            rng_key_init=rng_init,
            rng_key_predictive=rng_pred,
        )
        beta_samples = jnp.asarray(posterior_node["beta_gene"]).reshape(-1)
        beta_mean = float(jnp.mean(beta_samples))
        beta_sd = float(jnp.std(beta_samples))
        phylo_var_mean = float(jnp.mean(posterior_node["phylo_var"]))
        ci_low, ci_high = jnp.percentile(beta_samples, jnp.array([2.5, 97.5]))
        or_samples = jnp.exp(beta_samples)
        or_mean = float(jnp.mean(or_samples))
        or_low, or_high = jnp.percentile(or_samples, jnp.array([2.5, 97.5]))
        pr_gt0, pr_lt0 = _smoothed_tail_probs(beta_samples)
        z_beta = float(abs(beta_mean) / max(beta_sd, 1e-8))
        return {
            "ok": True,
            "beta_mean": beta_mean,
            "beta_sd": beta_sd,
            "beta_ci": (float(ci_low), float(ci_high)),
            "phylo_var_mean": phylo_var_mean,
            "or_mean": or_mean,
            "or_ci": (float(or_low), float(or_high)),
            "pr_gt0": pr_gt0,
            "pr_lt0": pr_lt0,
            "stat_abs_beta": abs(beta_mean),
            "stat_z_beta": z_beta,
            "conv": conv_node,
            "final_elbo": float(conv_node.get("final_loss", 0.0)),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


__all__ = ["_node_worker_init", "_node_worker_eval"]
