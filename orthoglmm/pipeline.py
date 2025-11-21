import argparse
import os
import sys
import json
import warnings
import time
import random as pyrandom
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
import numpy as np
from typing import Literal
import pandas as pd
import dendropy
from collections import Counter
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal, AutoLowRankMultivariateNormal, AutoGuideList
from numpyro import handlers
from numpyro.infer.initialization import init_to_value
from orthoglmm.permutation import derive_clade_blocks, permute_within_blocks

# -----------------------------------------------------------------------------
# Parallel node test worker context (initialized per process)
# -----------------------------------------------------------------------------

_NODE_WORKER_CTX: dict | None = None

def _node_worker_init(y_arr, L_arr, mvn_jitter_val, step_size, svi_steps, svi_min_steps,
                      svi_early_stop, svi_window, svi_tol, grad_clip, threads, base_seed: int | None = None):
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
    """Evaluate one node test inside a worker process. Returns a small JSON-serializable dict."""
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

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def _ensure_finite(name, array):
    """Raise a ``ValueError`` if ``array`` contains NaN or infinite values."""
    arr = jnp.asarray(array)
    if not bool(jnp.isfinite(arr).all()):
        raise ValueError(f"{name} contains NaN or infinite values")


def _smoothed_tail_probs(samples):
    arr = jnp.asarray(samples)
    n = int(arr.size)
    if n <= 0:
        return 0.5, 0.5
    gt = float(jnp.sum(arr > 0))
    lt = float(jnp.sum(arr < 0))
    eq = float(n - gt - lt)
    denom = float(n + 1.0)
    pr_gt0 = (gt + 0.5 * eq + 0.5) / denom
    pr_lt0 = (lt + 0.5 * eq + 0.5) / denom
    eps = 1e-6
    pr_gt0 = float(np.clip(pr_gt0, eps, 1.0 - eps))
    pr_lt0 = float(np.clip(pr_lt0, eps, 1.0 - eps))
    total = pr_gt0 + pr_lt0
    if total <= 0.0:
        return 0.5, 0.5
    pr_gt0 /= total
    pr_lt0 /= total
    return pr_gt0, pr_lt0

# Allow this script to be executed directly or as a module
if __package__ is None or __package__ == "":
    parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, parent)
    from orthoglmm.reconciliation import reconcile_and_count_events
else:
    from .reconciliation import reconcile_and_count_events


def load_busco_vector(
    busco_file: str,
    species_list: list[str],
    species_col: str = "Species",
    value_col: str = "Complete",
    normalize: bool = True,
):
    """Load BUSCO completeness vector aligned to a species list.

    Parameters are intentionally flexible because BUSCO exports are often tab- or
    comma-delimited depending on upstream tooling.
    """

    if not busco_file:
        return None
    df = pd.read_csv(busco_file, sep=None, engine="python")
    if species_col not in df.columns or value_col not in df.columns:
        raise ValueError(f"BUSCO file missing required columns: {species_col}, {value_col}")
    mapping = dict(zip(df[species_col].astype(str), df[value_col].astype(float)))
    values = []
    for sp in species_list:
        values.append(mapping.get(sp, np.nan))
    arr = np.array(values, dtype=float)
    if normalize and np.nanmax(arr) > 1.5:  # likely percentages 0-100
        arr = arr / 100.0
    return arr


def load_data(
    species_list_file,
    cov_matrix_file,
    phenotype_file,
    phenotype_column,
    drop_missing_phenotypes: bool = True,
    busco_file: str | None = None,
    return_busco: bool = False,
    busco_column: str | None = None,
    covariate_columns: list[str] | None = None,
):
    """Loads all the necessary data for the analysis.

    If ``drop_missing_phenotypes`` is True, species with ambiguous/absent phenotype
    annotations are removed (and the covariance and species list are filtered to match).
    When ``busco_file`` is provided and ``return_busco`` is True, the aligned BUSCO
    completeness vector is returned as the 4th element of the tuple.
    """
    species_list = np.loadtxt(species_list_file, dtype=str).tolist()
    n_species = len(species_list)
    # Load as float32 to reduce memory/compile pressure
    P_reg = jnp.array(np.loadtxt(cov_matrix_file), dtype=jnp.float32)
    # Ensure exact symmetry to avoid MVN numerical issues due to tiny asymmetries
    P_reg = 0.5 * (P_reg + P_reg.T)
    _ensure_finite("covariance matrix", P_reg)
    if P_reg.shape[0] != n_species:
        raise ValueError(
            "Mismatch between species list and covariance matrix dimensions."
        )

    # Check for positive definiteness
    try:
        eigvals = jnp.linalg.eigvalsh(P_reg)
        if jnp.any(eigvals <= 0):
            warnings.warn(
                f"Covariance matrix from {cov_matrix_file} is not positive definite. Smallest eigenvalue: {jnp.min(eigvals)}",
                UserWarning,
            )
    except jnp.linalg.LinAlgError:
        warnings.warn(
            f"Could not compute eigenvalues for covariance matrix from {cov_matrix_file}. It may be ill-conditioned.",
            UserWarning,
        )

    pheno_df = pd.read_csv(phenotype_file, sep=None, engine="python")
    pheno_df.columns = pheno_df.columns.str.strip()

    def to_binary_or_nan(x):
        val = str(x).strip().lower()
        pos = {"yes", "eusocial", "1", "1.0", "true"}
        neg = {"no", "solitary", "0", "0.0", "false"}
        missing = {"", "na", "nan", "none", "unknown"}
        if val in pos:
            return 1
        if val in neg:
            return 0
        if val in missing:
            return np.nan
        # Unrecognized: treat as missing to avoid biasing toward 0
        return np.nan

    if phenotype_column not in pheno_df.columns:
        raise ValueError(f"Phenotype column '{phenotype_column}' not found in {phenotype_file}")

    pheno_df["pheno_binary"] = pheno_df[phenotype_column].apply(to_binary_or_nan)
    pheno_df_aligned = pheno_df.set_index("Species").reindex(species_list)
    mask = ~pheno_df_aligned["pheno_binary"].isna()
    if drop_missing_phenotypes:
        # Filter species list and covariance to observed phenotypes only
        kept_idx = np.where(mask.values)[0]
        if kept_idx.size == 0:
            raise ValueError("No species with non-missing phenotype after filtering.")
        species_list = [species_list[i] for i in kept_idx]
        P_reg = P_reg[jnp.array(kept_idx)][:, jnp.array(kept_idx)]
        pheno_vals = pheno_df_aligned["pheno_binary"].values[kept_idx]
    else:
        # If not dropping, impute missing with NaN sentinel and raise later if used
        pheno_vals = pheno_df_aligned["pheno_binary"].values
    y_phenotype = jnp.array(pheno_vals, dtype=jnp.int32)
    _ensure_finite("phenotype vector", y_phenotype)
    busco_vec = None
    if busco_column:
        col_norm = {c.lower().strip(): c for c in pheno_df.columns}
        key = busco_column.lower().strip()
        if key not in col_norm:
            raise ValueError(f"BUSCO column '{busco_column}' not found in phenotype file")
        busco_vec = pheno_df.set_index("Species").reindex(species_list)[col_norm[key]].to_numpy()
        # Normalize if likely percentage
        if np.nanmax(busco_vec) > 1.5:
            busco_vec = busco_vec / 100.0

    elif busco_file:
        busco_vec = load_busco_vector(busco_file, species_list)
        if drop_missing_phenotypes and busco_vec is not None:
            busco_vec = busco_vec[: len(species_list)]

    cov_mat = None
    cov_names: list[str] = []
    if covariate_columns:
        cov_cols_clean = [c.strip() for c in covariate_columns]
        pheno_lower = {c.lower().strip(): c for c in pheno_df.columns}
        mats = []
        for col in cov_cols_clean:
            if col.lower() not in pheno_lower:
                raise ValueError(f"Covariate column '{col}' not found in phenotype file")
            cname = pheno_lower[col.lower()]
            cov_names.append(cname)
            mats.append(pheno_df.set_index("Species").reindex(species_list)[cname].to_numpy(dtype=float))
        cov_mat = np.column_stack(mats) if mats else None

    if return_busco:
        return species_list, P_reg, y_phenotype, busco_vec, cov_mat, cov_names
    return species_list, P_reg, y_phenotype


def compute_bridge_weights(y_trait, phylo_cov, scale: float = 5.0, r2_disable: float = 0.95):
    """Light wrapper around ``solver.get_bridge_weights`` with safe fallback.

    Returns a NumPy array of weights (all 1.0 on error).
    """

    try:
        from orthoglmm.solver import get_bridge_weights as _gbw

        return np.asarray(_gbw(np.asarray(y_trait, float), np.asarray(phylo_cov, float), scale=scale, r2_disable=r2_disable))
    except Exception:
        return np.ones_like(np.asarray(y_trait, float))


def prepare_trait_inputs(
    species_list_file: str,
    cov_matrix_file: str,
    phenotype_file: str,
    phenotype_column: str,
    *,
    drop_missing_phenotypes: bool = True,
    busco_column: str | None = None,
    covariate_columns: list[str] | None = None,
    bridge_scale: float = 5.0,
    bridge_r2_disable: float = 0.95,
):
    """Convenience wrapper to load trait data, covariates, and bridge weights.

    Returns a dict containing species_list, covariance, phenotype vector, optional
    BUSCO vector, covariate matrix, covariate names, and bridge weights suitable
    for passing to the ridge solver.
    """

    species_list, P_reg, y_phenotype, busco_vec, cov_mat, cov_names = load_data(
        species_list_file,
        cov_matrix_file,
        phenotype_file,
        phenotype_column,
        drop_missing_phenotypes=drop_missing_phenotypes,
        busco_column=busco_column,
        covariate_columns=covariate_columns,
        return_busco=True,
    )

    bridge_weights = compute_bridge_weights(np.asarray(y_phenotype, float), np.asarray(P_reg, float), scale=bridge_scale, r2_disable=bridge_r2_disable)

    return {
        "species_list": species_list,
        "phylo_cov": np.asarray(P_reg, float),
        "phenotype": np.asarray(y_phenotype, float),
        "busco": None if busco_vec is None else np.asarray(busco_vec, float),
        "covariates": cov_mat,
        "covariate_names": cov_names,
        "bridge_weights": bridge_weights,
    }


def _leaf_label(leaf) -> str:
    # Prefer taxon label; fallback to node label
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def _iter_leaves_under(node):
    # Recursively yield leaves under a dendropy Node
    if node.is_leaf():
        yield node
    else:
        for child in node.child_node_iter():
            yield from _iter_leaves_under(child)


def get_species_for_node(node):
    """Helper to get cleaned species names from a node's leaves."""
    if not node:
        return []

    def clean_leaf_name(leaf_name):
        name_part = leaf_name.split("|")[0]
        name_parts = name_part.split("_")
        if len(name_parts) >= 2:
            return f"{name_parts[0]}_{name_parts[1]}"
        return name_part

    species = []
    for leaf in _iter_leaves_under(node):
        nm = _leaf_label(leaf)
        species.append(clean_leaf_name(nm))
    return species


def generate_predictors_from_tree(gene_tree, species_list):
    """Generates presence/absence and copy number vectors from a gene tree.

    Normalizes leaf labels to Genus_species by:
    - stripping anything after '|'
    - taking only the first two underscore-separated parts
    """
    def _normalize_species_name(leaf_name: str) -> str:
        # Strategy:
        # - If a '|' is present, drop everything after it, then reduce to Genus_species.
        #   (labels with '|' usually include a short code third token that isn't in species_list.)
        # - If no '|', strip a trailing gene-id suffix like '_g12345.t1' but keep any
        #   remaining tokens (e.g., '_braker_aa') because species_list may include them.
        base = leaf_name.strip()
        if "|" in base:
            base = base.split("|")[0].strip()
            parts = [p for p in base.split("_") if p]
            if len(parts) >= 2:
                return f"{parts[0]}_{parts[1]}"
            return base
        # No pipe: remove a trailing _gNNN[.tM] pattern if present
        import re as _re
        base = _re.sub(r"_g\d+(?:\.t\d+)?$", "", base)
        return base

    species_in_tree = []
    for leaf in gene_tree.leaf_node_iter():
        nm = _leaf_label(leaf)
        species_in_tree.append(_normalize_species_name(nm))

    species_counts = Counter(species_in_tree)
    x_presence = jnp.array(
        [1 if sp in species_counts else 0 for sp in species_list], dtype=jnp.int32
    )
    x_copynumber = jnp.array(
        [species_counts.get(sp, 0) for sp in species_list], dtype=jnp.int32
    )
    return x_presence, x_copynumber


def generate_reconciliation_predictors(species_tree_file, gene_tree_file, species_list):
    """Generates duplication and loss count vectors from reconciliation."""
    events = reconcile_and_count_events(species_tree_file, gene_tree_file, quiet=True)
    if not events:
        return None, None
    x_duplications = jnp.array(
        [events.get(sp, {}).get("duplications", 0) for sp in species_list],
        dtype=jnp.int32,
    )
    x_losses = jnp.array(
        [events.get(sp, {}).get("losses", 0) for sp in species_list], dtype=jnp.int32
    )
    return x_duplications, x_losses


def run_svi(
    model,
    *args,
    num_steps=4000,
    step_size=0.001,
    posterior_samples=5000,
    window=50,
    tol=1e-3,
    return_sites=None,
    enable_early_stop=True,
    min_steps=200,
    init_locs: dict | None = None,
    grad_clip_norm: float = 1.0,
    rng_key_init=None,
    rng_key_predictive=None,
    vi_guide: str = "meanfield",
    model_family: str = "",
    likelihood_power: float = 1.0,
    elbo_name: str = "trace",
    elbo_alpha: float = 0.5,
):
    """Run SVI with optional early stopping and return posterior and convergence info.

    vi_guide: 'meanfield' or 'lowrank:k' (k=int) to control guide structure.
    model_family: label like 'logistic','poisson','nb','zinb' (informational only).
    likelihood_power: scale factor in (0,1] for observed likelihood terms.
    elbo_name: 'trace' or 'renyi' (if available), elbo_alpha for Renyi.
    """

    def _is_global(site):
        nm = site.get("name", "")
        return nm in {"intercept", "beta_pheno", "phylo_var", "overdisp_alpha", "intercept_zi", "beta_zi"}

    def _build_guide(guide_spec: str, mdl):
        base_meanfield = AutoNormal(mdl, init_loc_fn=init_to_value(values=init_locs)) if init_locs else AutoNormal(mdl)
        if isinstance(guide_spec, str) and guide_spec.startswith("lowrank:"):
            try:
                k = int(str(guide_spec).split(":", 1)[1])
            except Exception:
                k = 8
            global_names = ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha", "intercept_zi", "beta_zi"]
            global_model = handlers.block(mdl, expose=global_names)
            local_model = handlers.block(mdl, hide=global_names)
            gl = AutoLowRankMultivariateNormal(global_model, rank=max(1, int(k)))
            lf = AutoNormal(local_model, init_loc_fn=init_to_value(values=init_locs)) if init_locs else AutoNormal(local_model)
            ag = AutoGuideList(mdl)
            ag.append(gl)
            ag.append(lf)
            return ag
        return base_meanfield

    scaled_model = handlers.scale(scale=float(likelihood_power))(model) if float(likelihood_power) != 1.0 else model
    guide = _build_guide(vi_guide, scaled_model)

    # ELBO selection
    loss_obj = Trace_ELBO()
    if elbo_name == "renyi":
        try:
            from numpyro.infer import RenyiELBO  # type: ignore
            loss_obj = RenyiELBO(alpha=float(elbo_alpha))
        except Exception:
            loss_obj = Trace_ELBO()
    # Prefer optax with gradient clipping when available; fall back to Adam
    try:
        import optax  # type: ignore
        from numpyro.optim import optax_to_numpyro as _optax_wrap
        _opt = optax.chain(
            optax.clip_by_global_norm(max(1e-8, float(grad_clip_norm))),
            optax.adam(step_size),
        )
        optimizer = _optax_wrap(_opt)
    except Exception:
        optimizer = numpyro.optim.Adam(step_size=step_size)
    svi = SVI(scaled_model, guide, optimizer, loss=loss_obj)

    # Deterministic per-call RNGs
    rng_init = rng_key_init if rng_key_init is not None else random.PRNGKey(0)
    if not enable_early_stop:
        # Fully compiled SVI loop for speed (no Python step loop)
        run_res = svi.run(rng_init, int(num_steps), *args, progress_bar=False)
        params = run_res.params
        losses_np = np.asarray(run_res.losses, dtype=float)
        final_elbo = float(losses_np[-1]) if len(losses_np) else float("nan")
        convergence_info = {
            "elbo_trajectory": losses_np.tolist(),
            "stabilization_iter": None,
            "stalled": False,
            "steps_run": int(num_steps),
        }
    else:
        # Python loop with early stopping
        state = svi.init(rng_init, *args)
        losses = []
        stabilization_iter = None
        final_steps = int(num_steps)
        for i in range(int(num_steps)):
            state, loss = svi.update(state, *args)
            loss_f = float(loss)
            losses.append(loss_f)
            if (i + 1) >= max(int(min_steps), int(window)):
                improvement = losses[-int(window)] - losses[-1]
                if improvement < float(tol):
                    stabilization_iter = i + 1
                    final_steps = i + 1
                    break
        losses_np = np.array(losses, dtype=float)
        if not np.isfinite(losses_np).all():
            raise ValueError(
                "Non-finite values encountered in ELBO trajectory; check data and priors for numerical issues."
            )
        final_elbo = float(losses_np[-1])
        stalled = False
        if len(losses_np) >= int(window):
            stalled = (losses_np[-int(window)] - losses_np[-1]) < float(tol)
            if stalled and stabilization_iter is None:
                stabilization_iter = len(losses_np)
        convergence_info = {
            "elbo_trajectory": losses_np.tolist(),
            "stabilization_iter": stabilization_iter,
            "stalled": stalled,
            "steps_run": final_steps,
        }

    rng_pred = rng_key_predictive if rng_key_predictive is not None else random.PRNGKey(1)
    posterior = Predictive(
        guide,
        params=(params if not enable_early_stop else svi.get_params(state)),
        num_samples=int(posterior_samples),
        return_sites=return_sites,
    )(rng_pred, *args)
    return posterior, final_elbo, {
        **convergence_info,
        "final_loss": final_elbo,
        "loss_trajectory": losses_np.tolist(),
    }


# --- Model Definitions ---


def gene_model_logistic(y_gene, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Models gene presence (y_gene) as a function of a phenotype (x_pheno)."""
    n_species = y_gene.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    # Flexible prior on the slope
    if beta_cfg and beta_cfg.get("type") == "gaussian":
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, float(beta_cfg.get("sd", 0.5))))
    elif beta_cfg and beta_cfg.get("type") == "hs":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * lam, 1e-6, 10.0)))
    elif beta_cfg and beta_cfg.get("type") == "hs-reg":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 8.0))
        scale_reg = jnp.sqrt((c2 * lam**2) / (c2 + (tau**2) * (lam**2)))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * scale_reg, 1e-6, 10.0)))
    else:
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 1.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_pheno * beta_pheno + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_gene)


def gene_model_poisson(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Models gene counts (y_counts) as a function of a phenotype (x_pheno)."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    if beta_cfg and beta_cfg.get("type") == "gaussian":
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, float(beta_cfg.get("sd", 0.5))))
    elif beta_cfg and beta_cfg.get("type") == "hs":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * lam, 1e-6, 10.0)))
    elif beta_cfg and beta_cfg.get("type") == "hs-reg":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 8.0))
        scale_reg = jnp.sqrt((c2 * lam**2) / (c2 + (tau**2) * (lam**2)))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * scale_reg, 1e-6, 10.0)))
    else:
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 1.0))
    # Use HalfNormal for more stable tails vs HalfCauchy
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_rate = intercept + x_pheno * beta_pheno + phylo_effects
    # Clamp the log-rate to avoid exp overflow and non-finite ELBO values
    rate = jnp.exp(jnp.clip(log_rate, -20.0, 20.0))
    numpyro.sample("y", dist.Poisson(rate), obs=y_counts)


def gene_model_nb(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Negative Binomial (Gamma-Poisson) PMM for counts with overdispersion.

    NB2 parameterization via Gamma-Poisson mixture: Var = mu + alpha * mu^2.
    """
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    if beta_cfg and beta_cfg.get("type") == "gaussian":
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, float(beta_cfg.get("sd", 0.5))))
    elif beta_cfg and beta_cfg.get("type") == "hs":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * lam, 1e-6, 10.0)))
    elif beta_cfg and beta_cfg.get("type") == "hs-reg":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 8.0))
        scale_reg = jnp.sqrt((c2 * lam**2) / (c2 + (tau**2) * (lam**2)))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * scale_reg, 1e-6, 10.0)))
    else:
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 1.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_mu = intercept + x_pheno * beta_pheno + phylo_effects
    mu = jnp.exp(jnp.clip(log_mu, -20.0, 20.0))
    # Overdispersion via concentration k ~ Gamma for stability; expose alpha=1/k as deterministic
    k_conc = numpyro.sample("overdisp_concentration", dist.Gamma(2.0, 1.0))
    numpyro.deterministic("overdisp_alpha", 1.0 / (k_conc + 1e-8))
    numpyro.sample("y", dist.NegativeBinomial2(mean=mu, concentration=k_conc), obs=y_counts)


def gene_model_zinb(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Zero-Inflated Negative Binomial with phylogenetic random effects on the count mean.

    - Count component: NB2 with mean mu = exp(intercept + beta*x + phylo_effects) and overdispersion alpha.
    - Zero-inflation component: pi = logistic(intercept_zi + beta_zi*x); no phylo RE in zero part for stability.

    For obs provided, we compute the exact mixture log-likelihood via numpyro.factor (no discrete z).
    For generative draws (obs=None), we sample z ~ Bernoulli(pi) and y_nb ~ NB, then set y = 0 if z=1 else y_nb.
    """
    n = y_counts.shape[0] if y_counts is not None else x_pheno.shape[0]
    # Count mean with phylogenetic random effects
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    if beta_cfg and beta_cfg.get("type") == "gaussian":
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, float(beta_cfg.get("sd", 0.5))))
    elif beta_cfg and beta_cfg.get("type") == "hs":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * lam, 1e-6, 10.0)))
    elif beta_cfg and beta_cfg.get("type") == "hs-reg":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 8.0))
        scale_reg = jnp.sqrt((c2 * lam**2) / (c2 + (tau**2) * (lam**2)))
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, jnp.clip(tau * scale_reg, 1e-6, 10.0)))
    else:
        beta_pheno = numpyro.sample("beta_pheno", dist.Normal(0, 1.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_mu = intercept + x_pheno * beta_pheno + phylo_effects
    mu = jnp.exp(jnp.clip(log_mu, -20.0, 20.0))
    # Overdispersion via concentration k ~ Gamma for stability; expose alpha deterministically
    k_conc = numpyro.sample("overdisp_concentration", dist.Gamma(2.0, 1.0))
    numpyro.deterministic("overdisp_alpha", 1.0 / (k_conc + 1e-8))
    # Zero-inflation component (no RE for stability)
    # Shrink ZI slope under null to reduce false inflation
    intercept_zi = numpyro.sample("intercept_zi", dist.Normal(0, 3.0))
    beta_zi = numpyro.sample("beta_zi", dist.Normal(0, 0.5))
    pi = jax.nn.sigmoid(intercept_zi + beta_zi * x_pheno)

    if y_counts is None:
        # Generative branch: sample z and NB2(mean=mu, concentration=k), then materialize y
        z = numpyro.sample("z", dist.Bernoulli(probs=pi))
        y_nb = numpyro.sample("y_nb", dist.NegativeBinomial2(mean=mu, concentration=k_conc))
        y = jnp.where(z == 1, 0, y_nb)
        numpyro.deterministic("y", y)
    else:
        # Observed branch: compute mixture log-likelihood directly
        y = y_counts
        nb = dist.NegativeBinomial2(mean=mu, concentration=k_conc)
        nb_lp = nb.log_prob(y)
        # Stable mixture log-likelihood via logaddexp
        is_zero = (y == 0)
        log1m_pi = jnp.log1p(-pi)
        log_p_zero = jnp.logaddexp(jnp.log(pi), log1m_pi + nb.log_prob(jnp.zeros_like(y)))
        log_p_pos = log1m_pi + nb_lp
        loglik = jnp.where(is_zero, log_p_zero, log_p_pos)
        numpyro.factor("y_loglik", jnp.sum(loglik))


def phenotype_model_logistic(y_pheno, x_gene, L_P, jitter: float = 1e-3):
    """Models a phenotype (y_pheno) as a function of a gene predictor (x_gene)."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene = numpyro.sample("beta_gene", dist.Normal(0, 1.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    # Non-centered parameterization avoiding per-step Cholesky.
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_gene * beta_gene + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def phenotype_model_logistic_null(y_pheno, L_P, jitter: float = 1e-3):
    """Intercept + phylogenetic random effect logistic model (no predictor).

    Used to simulate phenotype replicates under H0 for parametric canary tests.
    """
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def pmm_logistic_random_slope(y_pheno, x_gene, L_P, jitter: float = 1e-3):
    """Bayesian PMM with phylogenetic random slopes for a binary outcome."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene_mean = numpyro.sample("beta_gene_mean", dist.Normal(0, 1.0))
    phylo_var_intercept = numpyro.sample("phylo_var_intercept", dist.HalfNormal(1.0))
    # Non-centered parameterization for intercept effect.
    eps1_i = numpyro.sample("eps1_intercept", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2_i = numpyro.sample("eps2_intercept", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects_intercept = jnp.sqrt(phylo_var_intercept + 1e-12) * (L_P @ eps1_i) + jnp.sqrt(jitter + 1e-12) * eps2_i
    phylo_var_slope = numpyro.sample("phylo_var_slope", dist.HalfNormal(1.0))
    # Non-centered parameterization for slope effect.
    eps1_s = numpyro.sample("eps1_slope", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2_s = numpyro.sample("eps2_slope", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects_slope = jnp.sqrt(phylo_var_slope + 1e-12) * (L_P @ eps1_s) + jnp.sqrt(jitter + 1e-12) * eps2_s
    # Random-slope formulation: slope varies by species around global mean
    beta_gene_per_species = beta_gene_mean + phylo_effects_slope
    mu = intercept + x_gene * beta_gene_per_species + phylo_effects_intercept
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)

# -----------------------------------------------------------------------------
# Result helpers for clearer naming and interpretability
# -----------------------------------------------------------------------------

def _add_logistic_result(results, old_prefix, new_key, desc, posterior, beta_key, phylo_var_key, conv):
    beta = posterior[beta_key]
    mean = float(jnp.mean(beta))
    sd = float(jnp.std(beta))
    ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
    or_point = float(jnp.exp(mean))
    or_samples = jnp.exp(beta)
    or_mean = float(jnp.mean(or_samples))
    or_low, or_high = jnp.percentile(or_samples, jnp.array([2.5, 97.5]))
    phylo_var_mean = float(jnp.mean(posterior[phylo_var_key]))
    pr_gt0, pr_lt0 = _smoothed_tail_probs(beta)
    bayes_two_sided = float(2 * min(pr_gt0, pr_lt0))

    # Backwards-compatible flat keys
    results[f"{old_prefix}_effect"] = mean
    results[f"{old_prefix}_ci_low"] = float(ci_low)
    results[f"{old_prefix}_ci_high"] = float(ci_high)
    results[f"{old_prefix}_phylo_var"] = phylo_var_mean
    results[f"{old_prefix}_final_elbo"] = conv.get("final_loss", None)
    results[f"{old_prefix}_convergence"] = conv

    # New structured, human-readable key
    results[new_key] = {
        "description": desc,
        "family": "logistic",
        "effect_logit": mean,
        "beta_sd": sd,
        "ci_logit": [float(ci_low), float(ci_high)],
        "odds_ratio": or_mean,
        "odds_ratio_point": or_point,
        "ci_or": [float(or_low), float(or_high)],
        "phylo_var_mean": phylo_var_mean,
        "post_pr_gt0": pr_gt0,
        "post_pr_lt0": pr_lt0,
        "bayes_two_sided": bayes_two_sided,
        "convergence": conv,
        # Canary-friendly continuous statistics
        "stat_abs_beta": abs(mean),
        "stat_z_beta": (abs(mean) / max(sd, 1e-8)),
    }


def _add_poisson_result(results, old_prefix, new_key, desc, posterior, beta_key, phylo_var_key, conv, family_label: str = "poisson"):
    beta = posterior[beta_key]
    mean = float(jnp.mean(beta))
    sd = float(jnp.std(beta))
    ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
    rr_point = float(jnp.exp(mean))
    rr_samples = jnp.exp(beta)
    rr_mean = float(jnp.mean(rr_samples))
    rr_low, rr_high = jnp.percentile(rr_samples, jnp.array([2.5, 97.5]))
    phylo_var_mean = float(jnp.mean(posterior[phylo_var_key]))
    overdisp_mean = None
    if "overdisp_alpha" in posterior:
        try:
            overdisp_mean = float(jnp.mean(posterior["overdisp_alpha"]))
        except Exception:
            overdisp_mean = None
    pr_gt0, pr_lt0 = _smoothed_tail_probs(beta)
    bayes_two_sided = float(2 * min(pr_gt0, pr_lt0))

    results[f"{old_prefix}_effect"] = mean
    results[f"{old_prefix}_ci_low"] = float(ci_low)
    results[f"{old_prefix}_ci_high"] = float(ci_high)
    results[f"{old_prefix}_phylo_var"] = phylo_var_mean
    results[f"{old_prefix}_final_elbo"] = conv.get("final_loss", None)
    results[f"{old_prefix}_convergence"] = conv

    results[new_key] = {
        "description": desc,
        "family": family_label,
        "effect_log_rate": mean,
        "beta_sd": sd,
        "ci_log_rate": [float(ci_low), float(ci_high)],
        "rate_ratio": rr_mean,
        "rate_ratio_point": rr_point,
        "ci_rate_ratio": [float(rr_low), float(rr_high)],
        "phylo_var_mean": phylo_var_mean,
        "overdisp_alpha_mean": overdisp_mean,
        "post_pr_gt0": pr_gt0,
        "post_pr_lt0": pr_lt0,
        "bayes_two_sided": bayes_two_sided,
        "convergence": conv,
        # Canary-friendly continuous statistics
        "stat_abs_beta": abs(mean),
        "stat_z_beta": (abs(mean) / max(sd, 1e-8)),
    }

def _refine_beta_variance(model, model_args_tuple, vi_means: dict, beta_name: str = "beta_pheno", likelihood_power: float = 1.0) -> float:
    """Approximate stdev(beta) via Laplace on the scalar beta, conditioning other sites at VI means.

    Returns standard deviation estimate (>=0) or NaN on failure.
    """
    try:
        cond = dict(vi_means)
        scaled_model = handlers.scale(scale=float(likelihood_power))(model) if float(likelihood_power) != 1.0 else model

        def neg_log_post_beta(b):
            cond[beta_name] = jnp.asarray(b)
            tr = handlers.trace(handlers.condition(scaled_model, data=cond)).get_trace(*model_args_tuple)
            lp = 0.0
            for site in tr.values():
                if site.get("type") == "sample":
                    lp = lp + jnp.sum(site.get("log_prob", 0.0))
            return -lp

        b0 = float(vi_means.get(beta_name, 0.0))
        h = jax.hessian(lambda bb: neg_log_post_beta(bb))(jnp.asarray(b0))
        h_val = float(h)
        if not np.isfinite(h_val) or h_val <= 0:
            return float("nan")
        var = 1.0 / (h_val + 1e-4)
        return float(np.sqrt(var))
    except Exception:
        return float("nan")


def main():
    parser = argparse.ArgumentParser(
        description="Run phylogenetic analysis for a single orthogroup."
    )
    parser.add_argument(
        "--preset",
        choices=["fast-screen", "robust-main", "full-discovery", "debug"],
        default=None,
        help=(
            "Convenience presets: fast-screen (presence only, fewer steps), "
            "robust-main (high-quality main tests, no node tests), full-discovery (default behavior), "
            "debug (small steps/samples, verbose, minimal PPC)."
        ),
    )
    parser.add_argument(
        "--orthogroup_id", required=True, help="ID of the orthogroup to process."
    )
    parser.add_argument(
        "--gene_tree_dir",
        default="./data",
        help="Directory containing gene tree files.",
    )
    parser.add_argument(
        "--species_list",
        default="species_names_new.txt",
        help="Path to the species list file.",
    )
    parser.add_argument(
        "--cov_matrix",
        default="covariance_matrix_new_regularized.txt",
        help="Path to the covariance matrix.",
    )
    parser.add_argument(
        "--phenotype_file", required=True, help="Path to the phenotype file."
    )
    parser.add_argument(
        "--phenotype_column",
        required=True,
        help="Name of the phenotype column to test.",
    )
    parser.add_argument(
        "--species_tree",
        default="SpeciesTree.tre",
        help="Path to the species tree file.",
    )
    parser.add_argument(
        "--run-node-tests",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable iterative testing of internal gene tree nodes.",
    )
    parser.add_argument(
        "--drop-missing-phenotypes",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Drop species with ambiguous or missing phenotype annotations.",
    )
    parser.add_argument(
        "--count-family",
        choices=["poisson", "nb", "zinb", "auto"],
        default="auto",
        help=(
            "Likelihood for count models: Poisson, Negative Binomial (NB2), Zero-Inflated NB (ZINB), "
            "or 'auto' to choose per-OG via a lightweight cascade."
        ),
    )
    parser.add_argument(
        "--run-count-models",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable copy-number (and reconciliation-based duplication/loss) count models.",
    )
    parser.add_argument(
        "--auto-od-thresh",
        type=float,
        default=1.5,
        help="Overdispersion ratio threshold (s^2 / mu) to stay Poisson (<= threshold).",
    )
    parser.add_argument(
        "--auto-zi-excess",
        type=float,
        default=0.10,
        help="Minimum excess zero fraction (obs - NB_mom) to escalate NB -> ZINB.",
    )
    parser.add_argument(
        "--auto-zi-min-zeros",
        type=int,
        default=10,
        help="Minimum number of observed zeros required to consider ZINB escalation.",
    )
    parser.add_argument("--vi-guide-presence", default="lowrank:8", help="Variational guide for presence model: 'meanfield' or 'lowrank:k'.")
    parser.add_argument("--vi-guide-counts", default="lowrank:8", help="Variational guide for counts model: 'meanfield' or 'lowrank:k'.")
    parser.add_argument("--beta-prior", choices=["gaussian", "hs", "hs-reg"], default="gaussian", help="Prior for beta_pheno (effect of phenotype).")
    parser.add_argument("--beta-prior-sd", type=float, default=0.5, help="Std dev for Gaussian beta prior.")
    parser.add_argument("--likelihood-power", type=float, default=0.9, help="Scale factor for observed likelihood terms (0<w<=1). Default 0.9.")
    parser.add_argument("--elbo", choices=["trace", "renyi"], default="trace", help="ELBO objective for SVI.")
    parser.add_argument("--elbo-alpha", type=float, default=0.5, help="Alpha for Renyi ELBO (if selected).")
    parser.add_argument("--laplace-refine", action=argparse.BooleanOptionalAction, default=True, help="Refine beta variance via Laplace after SVI.")
    parser.add_argument(
        "--svi-steps", type=int, default=4000, help="Number of SVI optimization steps."
    )
    parser.add_argument(
        "--svi-step-size", type=float, default=0.001, help="SVI optimizer step size."
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Global-norm gradient clipping for SVI (via optax if available).",
    )
    parser.add_argument(
        "--svi-early-stop",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable ELBO early stopping during SVI (window/tol/min-steps control behavior).",
    )
    parser.add_argument(
        "--svi-early-window",
        type=int,
        default=50,
        help="Window size for ELBO improvement check.",
    )
    parser.add_argument(
        "--svi-early-tol",
        type=float,
        default=1e-3,
        help="Minimum ELBO improvement over the window to continue training.",
    )
    parser.add_argument(
        "--svi-min-steps",
        type=int,
        default=200,
        help="Minimum SVI steps before early stopping can trigger.",
    )
    parser.add_argument(
        "--mvn-jitter",
        type=float,
        default=1e-3,
        help="Diagonal jitter added to phylogenetic covariance for numerical stability.",
    )
    parser.add_argument(
        "--min-prevalence",
        type=float,
        default=0.05,
        help="Warn (and optionally filter downstream) if gene presence prevalence is below this fraction.",
    )
    parser.add_argument(
        "--max-prevalence",
        type=float,
        default=0.95,
        help="Warn (and optionally filter downstream) if gene presence prevalence is above this fraction.",
    )
    parser.add_argument(
        "--posterior-samples",
        type=int,
        default=2000,
        help="Number of posterior samples to draw from the variational guide.",
    )
    parser.add_argument(
        "--master-seed",
        type=int,
        default=324726990,
        help="Master seed used to derive deterministic per-orthogroup RNG keys.",
    )
    parser.add_argument(
        "--run-canary-null",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, run opt-in null checks (phenotype permutations) and store under 'canary_null'.",
    )
    parser.add_argument(
        "--perm-scheme",
        choices=["iid", "clade", "param"],
        default="iid",
        help="Canary null scheme: iid shuffle, clade-blocked shuffle, or parametric phenotype null.",
    )
    parser.add_argument(
        "--perm-target-blocks",
        type=int,
        default=16,
        help="Target number of monophyletic blocks for clade permutations (perm-scheme=clade).",
    )
    parser.add_argument(
        "--perm-block-sweep",
        type=str,
        default=None,
        help="Optional comma-separated list of block counts to sweep for clade permutations (e.g., '8,16,32').",
    )
    parser.add_argument(
        "--canary-repeats",
        type=int,
        default=1,
        help="Number of phenotype permutations to run when --run-canary-null is enabled.",
    )
    parser.add_argument(
        "--node-posterior-samples",
        type=int,
        default=250,
        help="Number of posterior samples for node tests (overrides --posterior-samples for node tests only).",
    )
    parser.add_argument(
        "--node-svi-steps",
        type=int,
        default=0,
        help="Number of SVI steps for node tests (0 = use --svi-steps).",
    )
    parser.add_argument(
        "--min_clade_size",
        type=int,
        default=10,
        help="Minimum number of species for a clade to be tested.",
    )
    parser.add_argument(
        "--max_node_tests",
        type=int,
        default=0,
        help="Optional cap on number of node tests to run (0 means no cap).",
    )
    parser.add_argument(
        "--node-order",
        choices=["postorder", "bfs", "random", "score"],
        default="postorder",
        help="Traversal/selection order for node testing.",
    )
    parser.add_argument(
        "--node-prefilter",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Enable a fast first-pass filter to prioritize promising nodes.",
    )
    parser.add_argument(
        "--node-prefilter-topk",
        type=int,
        default=0,
        help="Keep only the top-K nodes by absolute prefilter score (0 = keep all that pass).",
    )
    parser.add_argument(
        "--node-prefilter-min-abs-z",
        type=float,
        default=0.0,
        help="Minimum absolute z-score in the prefilter to keep a node (0 = no threshold).",
    )
    parser.add_argument(
        "--node-early-stop",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Stop node testing early if no promising nodes are found within a patience window.",
    )
    parser.add_argument(
        "--node-early-stop-p",
        type=float,
        default=0.05,
        help="Bayesian two-sided p threshold to count a node as a 'hit' for early stopping.",
    )
    parser.add_argument(
        "--node-early-stop-patience",
        type=int,
        default=50,
        help="Number of consecutive node tests without a 'hit' before stopping early.",
    )
    parser.add_argument(
        "--node-second-pass",
        choices=["none", "laplace", "svi"],
        default="svi",
        help="Optional second-pass screening to refine candidates before full SVI.",
    )
    parser.add_argument(
        "--node-second-pass-topk",
        type=int,
        default=0,
        help="For second pass = laplace, keep only top-K by |z| (0 = keep all).",
    )
    parser.add_argument(
        "--node-second-pass-min-abs-z",
        type=float,
        default=0.0,
        help="For second pass = laplace, minimum |z| to keep a node (0 = none).",
    )
    parser.add_argument(
        "--node-vmap-screen",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Enable fast vectorized logistic ridge screening (vmap) across candidate nodes before SVI (default off).",
    )
    parser.add_argument(
        "--node-vmap-topk",
        type=int,
        default=0,
        help="After vmap screening, keep only top-K by |z| (0 = keep all).",
    )
    parser.add_argument(
        "--node-vmap-min-abs-z",
        type=float,
        default=0.0,
        help="After vmap screening, minimum |z| to keep a node (0 = no threshold).",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to write JSON results (default: <orthogroup_id>.json)",
    )
    parser.add_argument(
        "--disable-jit",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Disable JAX JIT to reduce XLA compile memory (slower but lighter).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Limit CPU threads (JAX/OMP/XLA) to reduce memory pressure (e.g., 1-4).",
    )
    parser.add_argument(
        "--oom-recovery",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="On OOM/resource errors during node SVI, retry once with reduced steps/samples.",
    )
    parser.add_argument(
        "--oom-recovery-factor",
        type=float,
        default=0.5,
        help="Factor to multiply node steps/samples by on OOM retry (0.5 halves them).",
    )
    parser.add_argument(
        "--clear-caches-every",
        type=int,
        default=0,
        help="Call jax.clear_caches() every N node fits (0 = never). Helps long runs reduce memory.",
    )
    parser.add_argument(
        "--jax-log-compiles",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Set JAX_LOG_COMPILES=1 to log any recompiles for diagnostics.",
    )
    parser.add_argument(
        "--ppc-samples",
        type=int,
        default=200,
        help="Posterior predictive draws for PPC summaries (0=disable). Lower to reduce memory.",
    )
    parser.add_argument(
        "--xla-allocator",
        type=str,
        default=None,
        help="Set XLA_PYTHON_CLIENT_ALLOCATOR (e.g., 'platform') to adjust memory behavior.",
    )
    parser.add_argument(
        "--xla-mem-fraction",
        type=float,
        default=None,
        help="Set XLA_PYTHON_CLIENT_MEM_FRACTION (0-1) to cap client memory usage.",
    )
    parser.add_argument(
        "--verbose",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Print progress updates for candidate selection and node testing.",
    )
    parser.add_argument(
        "--calibration-file",
        type=str,
        default=None,
        help=(
            "Path to a JSON calibrator that maps z_beta to calibrated p-values via isotonic regression. "
            "If provided, adds 'p_calibrated_isotonic' to presence/copynumber blocks."
        ),
    )
    parser.add_argument(
        "--node-parallel-workers",
        type=int,
        default=0,
        help="If > 0, run node tests in parallel with this many worker processes.",
    )
    parser.add_argument(
        "--node-parallel-mode",
        choices=["independent", "by_depth"],
        default="by_depth",
        help="Parallel strategy for node tests: independent (no warm-starts) or by_depth (preserve parent→child warm-starts).",
    )
    parser.add_argument(
        "--node-batch-size",
        type=int,
        default=32,
        help="Submit node tests to the parallel pool in batches of this size (memory throttle).",
    )
    parser.add_argument(
        "--node-min-balance",
        type=float,
        default=0.3,
        help="Minimum class balance for clade membership (min(n_in, n_out)/N) to accept a node (0-0.5).",
    )
    parser.add_argument(
        "--node-require-both-classes",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, require both phenotype classes (0 and 1) on each side (in/out) of the clade; defaults to false to allow perfectly aligned splits.",
    )
    parser.add_argument(
        "--node-min-pos-per-side",
        type=int,
        default=1,
        help="Minimum number of phenotype=1 in each side (in/out) when --node-require-both-classes is enabled.",
    )
    parser.add_argument(
        "--node-canary-permutes",
        type=int,
        default=0,
        help="For node tests, number of phenotype permutations to run on a small random subset of nodes to estimate a null p-value pool (0=disable).",
    )
    parser.add_argument(
        "--node-canary-sample",
        type=int,
        default=50,
        help="Max number of candidate nodes to sample per OG for node canary permutations.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="When not a TTY, print a progress line every N completed node tests.",
    )
    args = parser.parse_args()

    # Apply presets (only for flags the user did not set explicitly)
    def _argv_has(*names: str) -> bool:
        toks = set(sys.argv[1:])
        return any(n in toks for n in names)

    def _maybe_set(name: str, value, *flag_names: str):
        if flag_names and _argv_has(*flag_names):
            return
        setattr(args, name, value)

    if args.preset:
        if args.preset == "fast-screen":
            _maybe_set("run_node_tests", False, "--run-node-tests", "--no-run-node-tests")
            _maybe_set("run_count_models", False, "--run-count-models", "--no-run-count-models")
            _maybe_set("svi_steps", 800, "--svi-steps")
            _maybe_set("svi_min_steps", 100, "--svi-min-steps")
            _maybe_set("posterior_samples", 500, "--posterior-samples")
            _maybe_set("laplace_refine", False, "--laplace-refine", "--no-laplace-refine")
            _maybe_set("vi_guide_presence", "meanfield", "--vi-guide-presence")
            _maybe_set("ppc_samples", 0, "--ppc-samples")
            _maybe_set("run_canary_null", False, "--run-canary-null", "--no-run-canary-null")
        elif args.preset == "robust-main":
            _maybe_set("run_node_tests", False, "--run-node-tests", "--no-run-node-tests")
            _maybe_set("run_count_models", True, "--run-count-models", "--no-run-count-models")
            _maybe_set("svi_steps", 6000, "--svi-steps")
            _maybe_set("svi_min_steps", 400, "--svi-min-steps")
            _maybe_set("posterior_samples", 4000, "--posterior-samples")
            _maybe_set("laplace_refine", True, "--laplace-refine", "--no-laplace-refine")
        elif args.preset == "full-discovery":
            pass  # keep defaults
        elif args.preset == "debug":
            _maybe_set("run_node_tests", False, "--run-node-tests", "--no-run-node-tests")
            _maybe_set("svi_steps", 200, "--svi-steps")
            _maybe_set("svi_min_steps", 50, "--svi-min-steps")
            _maybe_set("posterior_samples", 200, "--posterior-samples")
            _maybe_set("node_posterior_samples", 100, "--node-posterior-samples")
            _maybe_set("node_svi_steps", 100, "--node-svi-steps")
            _maybe_set("ppc_samples", 10, "--ppc-samples")
            _maybe_set("verbose", True, "--verbose", "--no-verbose")
            _maybe_set("jax_log_compiles", True, "--jax-log-compiles", "--no-jax-log-compiles")
            _maybe_set("disable_jit", True, "--disable-jit", "--no-disable-jit")

    output_file = args.output_file or f"{args.orthogroup_id}.json"

    # Apply low-memory runtime options BEFORE any JAX work happens.
    try:
        # Optional logging of compiles for diagnostics
        if getattr(args, "jax_log_compiles", False):
            os.environ.setdefault("JAX_LOG_COMPILES", "1")
        # Optional allocator/memory fraction hints (mostly relevant on GPU; harmless on CPU)
        if getattr(args, "xla_allocator", None):
            os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", str(args.xla_allocator))
        if getattr(args, "xla_mem_fraction", None) is not None:
            os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(args.xla_mem_fraction))
        # Ensure we stay on CPU; avoids accidental GPU init and big allocations.
        jax.config.update("jax_platform_name", "cpu")
        # Optionally disable JIT to avoid large XLA codegen on big models.
        if args.disable_jit:
            jax.config.update("jax_disable_jit", True)
        # CPU threading: enable XLA/Eigen multithreading and set thread budget explicitly.
        if args.threads is not None and args.threads > 0:
            t = int(args.threads)
            os.environ.setdefault("OMP_NUM_THREADS", str(t))
            os.environ.setdefault("JAX_NUM_THREADS", str(t))
            prev = os.environ.get("XLA_FLAGS", "").strip()
            eigen_flags = "--xla_cpu_multi_thread_eigen=true"
            os.environ["XLA_FLAGS"] = (prev + (" " if prev else "") + eigen_flags).strip()
        # Avoid large preallocations by the XLA Python client (mostly relevant on GPU but harmless on CPU)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    except Exception:
        # Best-effort; continue even if environment tweaking fails
        pass

    try:
        species_list, P_reg, y_phenotype = load_data(
            args.species_list,
            args.cov_matrix,
            args.phenotype_file,
            args.phenotype_column,
            drop_missing_phenotypes=args.drop_missing_phenotypes,
        )
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error loading input data: {e}",
        }
        print(
            f"[{args.orthogroup_id}] Error loading input data: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    gene_tree_file = os.path.join(args.gene_tree_dir, f"{args.orthogroup_id}_tree.txt")
    try:
        gene_tree = dendropy.Tree.get(
            path=gene_tree_file, schema="newick", preserve_underscores=True
        )
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error loading gene tree: {e}",
        }
        # Also report to stderr for visibility in logs
        print(
            f"[{args.orthogroup_id}] Error loading gene tree {gene_tree_file}: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    try:
        x_presence, x_copynumber = generate_predictors_from_tree(gene_tree, species_list)
        _ensure_finite("gene presence vector", x_presence)
        _ensure_finite("gene copy number vector", x_copynumber)
        x_duplications, x_losses = generate_reconciliation_predictors(
            args.species_tree, gene_tree_file, species_list
        )
        if x_duplications is not None:
            _ensure_finite("duplication counts", x_duplications)
        if x_losses is not None:
            _ensure_finite("loss counts", x_losses)
    except Exception as e:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": f"Error generating predictors: {e}",
        }
        print(
            f"[{args.orthogroup_id}] Error generating predictors: {e}",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    if x_presence is None or int(jnp.sum(x_presence)) == 0:
        error_result = {
            "orthogroup_id": args.orthogroup_id,
            "error": "No species with gene present in tree.",
        }
        # Also report to stderr for visibility in logs
        print(
            f"[{args.orthogroup_id}] No species with gene present in tree.",
            file=sys.stderr,
        )
        with open(output_file, "w") as fh:
            json.dump(error_result, fh, default=float)
        sys.exit(1)

    results = {"orthogroup_id": args.orthogroup_id, "schema_version": 2}

    # Optional: load isotonic calibration mapping for z_beta -> p
    _iso_presence = None
    _iso_copynum = None
    try:
        if getattr(args, "calibration_file", None):
            import json as _json
            with open(args.calibration_file, "r") as _fh:
                _cal = _json.load(_fh)
            if isinstance(_cal, dict) and _cal.get("stat") == "z_beta":
                if isinstance(_cal.get("presence"), dict):
                    _iso_presence = (
                        list(map(float, _cal["presence"].get("z", []))),
                        list(map(float, _cal["presence"].get("p", []))),
                    )
                if isinstance(_cal.get("copynumber"), dict):
                    _iso_copynum = (
                        list(map(float, _cal["copynumber"].get("z", []))),
                        list(map(float, _cal["copynumber"].get("p", []))),
                    )
                results["calibration"] = {
                    "file": str(args.calibration_file),
                    "stat": "z_beta",
                    "presence_steps": (len(_iso_presence[0]) if _iso_presence else 0),
                    "copynumber_steps": (len(_iso_copynum[0]) if _iso_copynum else 0),
                }
    except Exception:
        pass

    def _iso_eval(z: float, mapping: tuple[list[float], list[float]] | None) -> float | None:
        if mapping is None or z is None or not (z == z):  # NaN check
            return None
        xs, ys = mapping
        if not xs or not ys:
            return None
        # Step function: find rightmost x <= z
        lo, hi = 0, len(xs) - 1
        if z <= xs[0]:
            return float(ys[0])
        if z >= xs[-1]:
            return float(ys[-1])
        # binary search
        while lo <= hi:
            mid = (lo + hi) // 2
            if xs[mid] <= z:
                lo = mid + 1
            else:
                hi = mid - 1
        idx = max(0, hi)
        return float(ys[idx])

    # ----------------------------------------------------------------------------
    # Automatic count-family selection (Poisson vs NB, optional ZINB escalation)
    # ----------------------------------------------------------------------------
    def _auto_select_count_family(x_counts: jnp.ndarray) -> tuple[str, dict]:
        try:
            x_np = np.asarray(x_counts, dtype=float)
            n = int(x_np.size)
            mu = float(np.mean(x_np)) if n > 0 else 0.0
            var = float(np.var(x_np)) if n > 0 else 0.0
            zeros = int(np.sum(x_np == 0))
            p0_obs = (zeros / n) if n > 0 else 0.0
            # Poisson zero probability
            p0_pois = float(np.exp(-mu)) if mu < 50 else 0.0  # guard overflow
            # NB2 method-of-moments: var = mu + alpha * mu^2  => alpha = max(0, (var - mu) / mu^2)
            if mu <= 1e-12:
                alpha_hat = 0.0
            else:
                alpha_hat = max(0.0, (var - mu) / max(mu * mu, 1e-12))
            # Convert to concentration k = 1/alpha; handle alpha=0 (Poisson limit)
            if alpha_hat <= 1e-12:
                k_hat = float("inf")
                p0_nb = p0_pois
            else:
                k_hat = 1.0 / alpha_hat
                # p0_NB = (k/(k+mu))^k = exp(k * (log k - log(k+mu)))
                p0_nb = float(np.exp(k_hat * (np.log(k_hat) - np.log(k_hat + mu))))
                p0_nb = float(np.clip(p0_nb, 0.0, 1.0))

            od_ratio = (var / mu) if mu > 0 else float("inf")

            # Rule 1: Poisson if near-Poisson dispersion and zeros match Poisson within +0.05
            if (od_ratio <= float(getattr(args, "auto_od_thresh", 1.5))) and (p0_obs <= p0_pois + 0.05):
                chosen = "poisson"
            else:
                chosen = "nb"

            # Optional Rule 2: escalate NB -> ZINB if clear zero-excess
            if chosen == "nb":
                zi_excess = p0_obs - p0_nb
                if (zeros >= int(getattr(args, "auto_zi_min_zeros", 10))) and (
                    zi_excess >= float(getattr(args, "auto_zi_excess", 0.10))
                ):
                    chosen = "zinb"

            diag = {
                "mu": mu,
                "var": var,
                "p0_obs": p0_obs,
                "p0_pois": p0_pois,
                "p0_nb_mom": p0_nb,
                "od_ratio": od_ratio,
                "zeros": zeros,
                "alpha_hat": alpha_hat,
                "k_hat": (None if not np.isfinite(k_hat) else k_hat),
                "rules": {
                    "od_thresh": float(getattr(args, "auto_od_thresh", 1.5)),
                    "zi_excess": float(getattr(args, "auto_zi_excess", 0.10)),
                    "zi_min_zeros": int(getattr(args, "auto_zi_min_zeros", 10)),
                },
            }
            return chosen, diag
        except Exception as _e:
            # Fail-safe: prefer NB for robustness
            return "nb", {"error": str(_e)}

    # Determine effective count family for this OG (or mark as skipped)
    count_family_eff = args.count_family
    count_select_diag = None
    if not getattr(args, "run_count_models", True):
        results["count_model_selection"] = {"strategy": "skipped", "selected": None, "reason": "run-count-models disabled"}
    else:
        if args.count_family == "auto":
            cf, diag = _auto_select_count_family(x_copynumber)
            count_family_eff = cf
            count_select_diag = diag
            if getattr(args, "verbose", False):
                print(f"[{args.orthogroup_id}] auto count-family -> {cf} (mu={diag.get('mu'):.3f}, var={diag.get('var'):.3f}, p0={diag.get('p0_obs'):.3f})")
            results["count_model_selection"] = {
                "strategy": "auto",
                "selected": count_family_eff,
                **({k: v for k, v in diag.items()} if isinstance(diag, dict) else {}),
            }
        else:
            results["count_model_selection"] = {"strategy": "fixed", "selected": count_family_eff}

    # Derive deterministic per-OG RNG seeds
    def _mix_seed(base: int, salt: int) -> int:
        v = (base ^ (salt * 0x9E3779B1)) & 0xFFFFFFFF
        return int(v)
    og_hash = abs(hash(str(args.orthogroup_id))) & 0xFFFFFFFF
    master = int(args.master_seed) & 0xFFFFFFFF
    seed_base = _mix_seed(master, og_hash)
    rng_init_main = random.PRNGKey(seed_base)
    rng_pred_main = random.PRNGKey(_mix_seed(seed_base, 0x85EBCA6B))

    # Precompute Cholesky once to avoid repeated in-model decompositions
    n_species = len(species_list)
    # Add a tiny jitter for numerical stability of the Cholesky itself
    L_P = jnp.linalg.cholesky(P_reg + 1e-6 * jnp.eye(n_species, dtype=P_reg.dtype))

    # Prevalence check
    try:
        prev = float(jnp.mean(x_presence))
        if prev < args.min_prevalence or prev > args.max_prevalence:
            results["prevalence_warning"] = {
                "prevalence": prev,
                "min_prevalence": float(args.min_prevalence),
                "max_prevalence": float(args.max_prevalence),
                "note": "Gene prevalence is extreme; estimates and permutations may be unstable.",
            }
    except Exception:
        pass

    # --- Enrichment Tests (gene ~ phenotype) ---
    try:
        posterior_pa, final_elbo_pa, conv_pa = run_svi(
            gene_model_logistic,
            x_presence,
            y_phenotype.astype(jnp.float32),
            L_P,
            args.mvn_jitter,
            {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)},
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            enable_early_stop=args.svi_early_stop,
            window=args.svi_early_window,
            tol=args.svi_early_tol,
            min_steps=args.svi_min_steps,
            grad_clip_norm=args.grad_clip_norm,
            return_sites=["intercept", "beta_pheno", "phylo_var"],
            rng_key_init=rng_init_main,
            rng_key_predictive=rng_pred_main,
            vi_guide=args.vi_guide_presence,
            model_family="logistic",
            likelihood_power=args.likelihood_power,
            elbo_name=args.elbo,
            elbo_alpha=args.elbo_alpha,
        )
        _add_logistic_result(
            results,
            old_prefix="pa_enrichment",
            new_key="gene_presence_enrichment",
            desc="Gene presence ~ phenotype (phylogenetic logistic mixed model)",
            posterior=posterior_pa,
            beta_key="beta_pheno",
            phylo_var_key="phylo_var",
            conv=conv_pa,
        )
        # Apply isotonic calibration on z_beta if mapping provided
        try:
            z0 = results.get("gene_presence_enrichment", {}).get("stat_z_beta")
            if z0 is not None:
                p_iso = _iso_eval(float(z0), _iso_presence)
                if p_iso is not None:
                    results["gene_presence_enrichment"]["p_calibrated_isotonic"] = float(p_iso)
        except Exception:
            pass
        if args.laplace_refine:
            try:
                vi_means_pa = {}
                for k in ["intercept", "beta_pheno", "phylo_var", "eps1", "eps2"]:
                    if k in posterior_pa:
                        vi_means_pa[k] = jnp.mean(posterior_pa[k], axis=0)
                sd_ref = _refine_beta_variance(
                    gene_model_logistic,
                    (x_presence, y_phenotype.astype(jnp.float32), L_P, args.mvn_jitter, {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)}),
                    vi_means_pa,
                    beta_name="beta_pheno",
                    likelihood_power=args.likelihood_power,
                )
                mu = float(jnp.mean(posterior_pa["beta_pheno"]))
                if np.isfinite(sd_ref) and sd_ref > 0:
                    results["gene_presence_enrichment"]["beta_sd_refined"] = float(sd_ref)
                    results["gene_presence_enrichment"]["z_beta_refined"] = float(mu / sd_ref)
                    try:
                        p_iso2 = _iso_eval(float(mu / sd_ref), _iso_presence)
                        if p_iso2 is not None:
                            results["gene_presence_enrichment"]["p_calibrated_isotonic_refined"] = float(p_iso2)
                    except Exception:
                        pass
            except Exception:
                pass
    except Exception as e:
        import traceback as _tb
        print(f"[{args.orthogroup_id}] PA enrichment error: {e}", file=sys.stderr)
        _tb.print_exc(file=sys.stderr)
        results["pa_enrichment_error"] = str(e)
    else:
        # Posterior predictive checks for presence model
        try:
            if int(getattr(args, "ppc_samples", 0)) > 0:
                pred_pa = Predictive(
                    gene_model_logistic,
                    params=posterior_pa,
                    num_samples=int(args.ppc_samples),
                    return_sites=["y"],
                )(random.PRNGKey(_mix_seed(seed_base, 0xA1)), None, y_phenotype.astype(jnp.float32), L_P, args.mvn_jitter)
                yrep = jnp.asarray(pred_pa["y"]).astype(jnp.float32)  # (S, n)
                # Observed statistic is mean of observed y_gene (x_presence)
                obs_mean = float(jnp.mean(x_presence))
                rep_means = jnp.mean(yrep, axis=1)
                p_ge = float(jnp.mean(rep_means >= obs_mean))
                p_le = 1.0 - p_ge
                ppc_two = float(2 * min(p_ge, p_le))
                rep_lo, rep_hi = jnp.percentile(rep_means, jnp.array([2.5, 97.5]))
                results["ppc_presence"] = {
                    "stat": "mean(y)",
                    "obs": obs_mean,
                    "rep_mean": float(jnp.mean(rep_means)),
                    "rep_ci": [float(rep_lo), float(rep_hi)],
                    "p_two_sided": ppc_two,
                }
        except Exception:
            pass

    try:
        if not getattr(args, "run_count_models", True):
            raise RuntimeError("SKIP_COUNTS")
        if count_family_eff == "poisson":
            count_model = gene_model_poisson
            count_sites = ["intercept", "beta_pheno", "phylo_var"]
        elif count_family_eff == "nb":
            count_model = gene_model_nb
            count_sites = ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha"]
        else:  # zinb
            count_model = gene_model_zinb
            count_sites = ["intercept", "beta_pheno", "phylo_var", "overdisp_alpha"]
        posterior_cn, final_elbo_cn, conv_cn = run_svi(
            count_model,
            x_copynumber,
            y_phenotype.astype(jnp.float32),
            L_P,
            args.mvn_jitter,
            {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)},
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            enable_early_stop=args.svi_early_stop,
            window=args.svi_early_window,
            tol=args.svi_early_tol,
            min_steps=args.svi_min_steps,
            grad_clip_norm=args.grad_clip_norm,
            return_sites=count_sites,
            rng_key_init=random.PRNGKey(_mix_seed(seed_base, 2)),
            rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 3)),
            vi_guide=args.vi_guide_counts,
            model_family=count_family_eff,
            likelihood_power=args.likelihood_power,
            elbo_name=args.elbo,
            elbo_alpha=args.elbo_alpha,
        )
        _add_poisson_result(
            results,
            old_prefix="cn_enrichment",
            new_key="gene_copynumber_enrichment",
            desc=(
                "Gene copy number ~ phenotype (phylogenetic ZINB PMM)" if count_family_eff == "zinb" else (
                    "Gene copy number ~ phenotype (phylogenetic NB PMM)" if count_family_eff == "nb" else
                    "Gene copy number ~ phenotype (phylogenetic Poisson PMM)"
                )
            ),
            posterior=posterior_cn,
            beta_key="beta_pheno",
            phylo_var_key="phylo_var",
            conv=conv_cn,
            family_label=("zinb" if count_family_eff == "zinb" else ("nb" if count_family_eff == "nb" else "poisson")),
        )
        # Apply isotonic calibration on z_beta for copy-number if mapping provided
        try:
            zc = results.get("gene_copynumber_enrichment", {}).get("stat_z_beta")
            if zc is not None:
                p_iso_c = _iso_eval(float(zc), _iso_copynum)
                if p_iso_c is not None:
                    results["gene_copynumber_enrichment"]["p_calibrated_isotonic"] = float(p_iso_c)
        except Exception:
            pass
        if args.laplace_refine:
            try:
                vi_means_cn = {}
                for k in count_sites:
                    if k in posterior_cn:
                        vi_means_cn[k] = jnp.mean(posterior_cn[k], axis=0)
                sd_ref_c = _refine_beta_variance(
                    count_model,
                    (x_copynumber, y_phenotype.astype(jnp.float32), L_P, args.mvn_jitter, {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)}),
                    vi_means_cn,
                    beta_name="beta_pheno",
                    likelihood_power=args.likelihood_power,
                )
                mu_c = float(jnp.mean(posterior_cn["beta_pheno"]))
                if np.isfinite(sd_ref_c) and sd_ref_c > 0:
                    results["gene_copynumber_enrichment"]["beta_sd_refined"] = float(sd_ref_c)
                    results["gene_copynumber_enrichment"]["z_beta_refined"] = float(mu_c / sd_ref_c)
                    try:
                        p_iso_c2 = _iso_eval(float(mu_c / sd_ref_c), _iso_copynum)
                        if p_iso_c2 is not None:
                            results["gene_copynumber_enrichment"]["p_calibrated_isotonic_refined"] = float(p_iso_c2)
                    except Exception:
                        pass
            except Exception:
                pass
    except Exception as e:
        if str(e) == "SKIP_COUNTS":
            results["cn_enrichment_error"] = "skipped (run-count-models disabled)"
        else:
            import traceback as _tb
            print(f"[{args.orthogroup_id}] CN enrichment error: {e}", file=sys.stderr)
            _tb.print_exc(file=sys.stderr)
            results["cn_enrichment_error"] = str(e)
    else:
        # Posterior predictive checks for copy-number model: mean and variance PPC
        try:
            if int(getattr(args, "ppc_samples", 0)) > 0:
                pred_cn = Predictive(
                    count_model,
                    params=posterior_cn,
                    num_samples=int(args.ppc_samples),
                    return_sites=["y"],
                )(random.PRNGKey(_mix_seed(seed_base, 0xB2)), None, y_phenotype.astype(jnp.float32), L_P, args.mvn_jitter)
                yrep = jnp.asarray(pred_cn["y"]).astype(jnp.float32)  # (S, n)
                obs_mean = float(jnp.mean(x_copynumber))
                obs_var = float(jnp.var(x_copynumber))
                rep_means = jnp.mean(yrep, axis=1)
                rep_vars = jnp.var(yrep, axis=1)
                p_ge_mean = float(jnp.mean(rep_means >= obs_mean))
                p_ge_var = float(jnp.mean(rep_vars >= obs_var))
                ppc_two_mean = float(2 * min(p_ge_mean, 1.0 - p_ge_mean))
                ppc_two_var = float(2 * min(p_ge_var, 1.0 - p_ge_var))
                lo_m, hi_m = jnp.percentile(rep_means, jnp.array([2.5, 97.5]))
                lo_v, hi_v = jnp.percentile(rep_vars, jnp.array([2.5, 97.5]))
                results["ppc_copynumber"] = {
                    "stat_mean": {"obs": obs_mean, "rep_mean": float(jnp.mean(rep_means)), "rep_ci": [float(lo_m), float(hi_m)], "p_two_sided": ppc_two_mean},
                    "stat_var": {"obs": obs_var, "rep_mean": float(jnp.mean(rep_vars)), "rep_ci": [float(lo_v), float(hi_v)], "p_two_sided": ppc_two_var},
                }
        except Exception:
            pass

    # Add simple ranking metrics across main tests
    import math as _math
    def _rank_block(block: dict | None, family: str) -> dict | None:
        if not isinstance(block, dict):
            return None
        p = block.get("bayes_two_sided")
        eff = block.get("effect_logit") if family == "logistic" else block.get("effect_log_rate")
        try:
            if p is None:
                return None
            p = float(p)
            score = float(-_math.log10(max(p, 1e-300)))
            return {
                "two_sided": p,
                "neglog10_p": score,
                "effect": float(eff) if eff is not None else None,
            }
        except Exception:
            return None

    pres_rank = _rank_block(results.get("gene_presence_enrichment"), "logistic")
    copy_rank = _rank_block(results.get("gene_copynumber_enrichment"), results.get("gene_copynumber_enrichment", {}).get("family", "poisson"))
    best_rank = None
    for r in [pres_rank, copy_rank]:
        if r is None:
            continue
        if best_rank is None or (r.get("neglog10_p", -1.0) > best_rank.get("neglog10_p", -1.0)):
            best_rank = r
    if pres_rank or copy_rank:
        results["ranking"] = {"presence": pres_rank, "copynumber": copy_rank, "best": best_rank}

    if getattr(args, "run_count_models", True) and x_duplications is not None and int(jnp.sum(x_duplications)) > 0:
        try:
            # For reconciliation-derived counts, mirror the selected family where sensible.
            cf_recon = count_family_eff if count_family_eff in ("poisson", "nb") else "nb"
            count_model = gene_model_nb if cf_recon == "nb" else gene_model_poisson
            count_sites = ["beta_pheno", "phylo_var"] + (["overdisp_alpha"] if cf_recon == "nb" else [])
            posterior_dup, final_elbo_dup, conv_dup = run_svi(
                count_model,
                x_duplications,
                y_phenotype.astype(jnp.float32),
                L_P,
                args.mvn_jitter,
                num_steps=args.svi_steps,
                step_size=args.svi_step_size,
                posterior_samples=args.posterior_samples,
                enable_early_stop=args.svi_early_stop,
                window=args.svi_early_window,
                tol=args.svi_early_tol,
                min_steps=args.svi_min_steps,
                grad_clip_norm=args.grad_clip_norm,
                return_sites=count_sites,
                rng_key_init=random.PRNGKey(_mix_seed(seed_base, 4)),
                rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 5)),
            )
            _add_poisson_result(
                results,
                old_prefix="dup_enrichment",
                new_key="gene_duplication_enrichment",
                desc=(
                    "Gene duplication counts ~ phenotype (phylogenetic NB PMM)"
                    if cf_recon == "nb"
                    else "Gene duplication counts ~ phenotype (phylogenetic Poisson PMM)"
                ),
                posterior=posterior_dup,
                beta_key="beta_pheno",
                phylo_var_key="phylo_var",
                conv=conv_dup,
                family_label=("nb" if cf_recon == "nb" else "poisson"),
            )
        except Exception as e:
            results["dup_enrichment_error"] = str(e)

    if getattr(args, "run_count_models", True) and x_losses is not None and int(jnp.sum(x_losses)) > 0:
        try:
            cf_recon = count_family_eff if count_family_eff in ("poisson", "nb") else "nb"
            count_model = gene_model_nb if cf_recon == "nb" else gene_model_poisson
            count_sites = ["beta_pheno", "phylo_var"] + (["overdisp_alpha"] if cf_recon == "nb" else [])
            posterior_loss, final_elbo_loss, conv_loss = run_svi(
                count_model,
                x_losses,
                y_phenotype.astype(jnp.float32),
                L_P,
                args.mvn_jitter,
                num_steps=args.svi_steps,
                step_size=args.svi_step_size,
                posterior_samples=args.posterior_samples,
                enable_early_stop=args.svi_early_stop,
                window=args.svi_early_window,
                tol=args.svi_early_tol,
                min_steps=args.svi_min_steps,
                grad_clip_norm=args.grad_clip_norm,
                return_sites=count_sites,
                rng_key_init=random.PRNGKey(_mix_seed(seed_base, 6)),
                rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 7)),
            )
            _add_poisson_result(
                results,
                old_prefix="loss_enrichment",
                new_key="gene_loss_enrichment",
                desc=(
                    "Gene loss counts ~ phenotype (phylogenetic NB PMM)"
                    if cf_recon == "nb"
                    else "Gene loss counts ~ phenotype (phylogenetic Poisson PMM)"
                ),
                posterior=posterior_loss,
                beta_key="beta_pheno",
                phylo_var_key="phylo_var",
                conv=conv_loss,
                family_label=("nb" if cf_recon == "nb" else "poisson"),
            )
        except Exception as e:
            results["loss_enrichment_error"] = str(e)

    # --- Gene Effect Tests (phenotype ~ gene) ---
    try:
        posterior_rs, final_elbo_rs, conv_rs = run_svi(
            pmm_logistic_random_slope,
            y_phenotype,
            x_presence,
            L_P,
            args.mvn_jitter,
            num_steps=args.svi_steps,
            step_size=args.svi_step_size,
            posterior_samples=args.posterior_samples,
            enable_early_stop=args.svi_early_stop,
            window=args.svi_early_window,
            tol=args.svi_early_tol,
            min_steps=args.svi_min_steps,
            grad_clip_norm=args.grad_clip_norm,
            return_sites=[
                "beta_gene_mean",
                "phylo_var_slope",
                "phylo_var_intercept",
            ],
            rng_key_init=random.PRNGKey(_mix_seed(seed_base, 8)),
            rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 9)),
        )
        # Back-compat flat keys
        results["pa_rs_effect"] = float(jnp.mean(posterior_rs["beta_gene_mean"]))
        results["pa_rs_ci_low"], results["pa_rs_ci_high"] = jnp.percentile(
            posterior_rs["beta_gene_mean"], jnp.array([2.5, 97.5])
        )
        results["pa_rs_slope_variance"] = float(
            jnp.mean(posterior_rs["phylo_var_slope"])
        )
        results["pa_rs_intercept_variance"] = float(
            jnp.mean(posterior_rs["phylo_var_intercept"])
        )
        results["pa_rs_final_elbo"] = conv_rs.get("final_loss", None)
        results["pa_rs_convergence"] = conv_rs

        # New structured, human-readable key
        beta = posterior_rs["beta_gene_mean"]
        mean = float(jnp.mean(beta))
        ci_low, ci_high = jnp.percentile(beta, jnp.array([2.5, 97.5]))
        results["phenotype_vs_gene_random_slope"] = {
            "description": "Phenotype ~ gene presence with phylogenetic random slopes (logistic PMM)",
            "family": "logistic",
            "effect_logit": mean,
            "ci_logit": [float(ci_low), float(ci_high)],
            "slope_variance": float(jnp.mean(posterior_rs["phylo_var_slope"])),
            "intercept_variance": float(jnp.mean(posterior_rs["phylo_var_intercept"])),
            "convergence": conv_rs,
        }
    except Exception as e:
        import traceback as _tb
        print(f"[{args.orthogroup_id}] Random-slope error: {e}", file=sys.stderr)
        _tb.print_exc(file=sys.stderr)
        results["pa_rs_error"] = str(e)

    # Effect-type annotations for quick interpretation
    def _label_from_block(block: dict | None, scale: str) -> str | None:
        if not isinstance(block, dict):
            return None
        if scale == "logit":
            eff = block.get("effect_logit")
            ci = block.get("ci_logit") or [None, None]
        else:
            eff = block.get("effect_log_rate")
            ci = block.get("ci_log_rate") or [None, None]
        try:
            lo, hi = float(ci[0]), float(ci[1])
            if lo > 0:
                return "strong_positive"
            if hi < 0:
                return "strong_negative"
            if eff is not None and abs(float(eff)) >= 0.5:
                return "weak_trend"
            return "uncertain"
        except Exception:
            return None

    labels = {}
    labels["presence"] = _label_from_block(results.get("gene_presence_enrichment"), "logit")
    labels["copynumber"] = _label_from_block(results.get("gene_copynumber_enrichment"), "log")
    labels["random_slope"] = _label_from_block(results.get("phenotype_vs_gene_random_slope"), "logit")
    results["labels"] = labels

    # --- Canary null tests (opt-in via --run-canary-null) ---
    if getattr(args, "run_canary_null", False) and int(args.canary_repeats) > 0:
        try:
            rng_np = np.random.default_rng(seed_base)
            results["canary_null"] = {"repeats": int(args.canary_repeats), "presence": [], "copynumber": []}

            # Prepare permutation/null generators once
            perm_scheme: Literal["iid", "clade", "param"] = getattr(args, "perm_scheme", "iid")
            clade_blocks = None
            posterior_null = None
            if perm_scheme == "clade":
                try:
                    # Optionally prepare multiple blockings for a sweep
                    sweep = None
                    if getattr(args, "perm_block_sweep", None):
                        try:
                            sweep = [int(s.strip()) for s in str(args.perm_block_sweep).split(",") if s.strip()]
                        except Exception:
                            sweep = None
                    block_map = {}
                    if sweep:
                        for b in sweep:
                            block_map[b] = derive_clade_blocks(args.species_tree, species_list, target_blocks=int(b))
                        clade_blocks = block_map.get(int(args.perm_target_blocks)) or derive_clade_blocks(args.species_tree, species_list, target_blocks=int(args.perm_target_blocks))
                    else:
                        clade_blocks = derive_clade_blocks(args.species_tree, species_list, target_blocks=int(args.perm_target_blocks))
                except Exception as _e:
                    warnings.warn(f"[canary] Failed to derive clade blocks ({_e}); falling back to iid.")
                    perm_scheme = "iid"
            elif perm_scheme == "param":
                try:
                    posterior_null, _, _ = run_svi(
                        phenotype_model_logistic_null,
                        y_phenotype,
                        L_P,
                        args.mvn_jitter,
                        num_steps=max(500, int(args.svi_steps // 2)),
                        step_size=args.svi_step_size,
                        posterior_samples=max(1000, int(args.posterior_samples // 2)),
                        return_sites=["intercept", "phylo_var", "eps1", "eps2"],
                        enable_early_stop=False,
                        window=args.svi_early_window,
                        tol=args.svi_early_tol,
                        min_steps=max(200, int(args.svi_min_steps // 2)),
                        grad_clip_norm=args.grad_clip_norm,
                        rng_key_init=random.PRNGKey(_mix_seed(seed_base, 37001)),
                        rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 37003)),
                    )
                    # Subsample posterior to a small pool of phenotype draws to cap memory
                    try:
                        # Infer available posterior sample size from one site
                        any_key = next(iter(posterior_null.keys()))
                        s_avail = int(posterior_null[any_key].shape[0])
                    except Exception:
                        s_avail = int(max(1, int(args.canary_repeats)))
                    s_pool = int(min(max(16, int(args.canary_repeats)), s_avail))
                    # Take the first s_pool posterior samples (deterministic, stable caching)
                    posterior_sub = {k: v[:s_pool] for k, v in posterior_null.items()}
                    pred_all = Predictive(
                        phenotype_model_logistic_null,
                        posterior_samples=posterior_sub,
                        return_sites=["y"],
                    )(random.PRNGKey(_mix_seed(seed_base, 47000)), y_phenotype, L_P, args.mvn_jitter)
                    _param_y_pool = jnp.array(pred_all["y"])  # shape (s_pool, n)
                except Exception as _e:
                    warnings.warn(f"[canary] Phenotype parametric null fit failed ({_e}); falling back to iid.")
                    perm_scheme = "iid"

            # Prepare per-block buckets for sensitivity analysis
            if perm_scheme == "clade" and 'block_map' in locals() and block_map:
                results["canary_null"]["presence_by_blocks"] = {str(k): [] for k in block_map.keys()}
                if getattr(args, "run_count_models", True):
                    results["canary_null"]["copynumber_by_blocks"] = {str(k): [] for k in block_map.keys()}

            import gc as _gc
            for rep in range(int(args.canary_repeats)):
                # Draw a phenotype replicate according to the selected scheme
                if perm_scheme == "iid":
                    perm = rng_np.permutation(len(y_phenotype))
                    y_perm = y_phenotype[perm]
                elif perm_scheme == "clade" and clade_blocks is not None:
                    # If sweeping, cycle through block sizes for sensitivity
                    if 'block_map' in locals() and block_map:
                        keys = sorted(block_map.keys())
                        b = keys[rep % len(keys)]
                        y_perm = jnp.array(permute_within_blocks(y_phenotype, block_map[b], rng_np))
                        _curr_blocks = b
                    else:
                        y_perm = jnp.array(permute_within_blocks(y_phenotype, clade_blocks, rng_np))
                        _curr_blocks = int(args.perm_target_blocks)
                elif perm_scheme == "param" and posterior_null is not None:
                    # Take one pre-generated draw to form a phenotype vector
                    try:
                        y_perm = jnp.array(_param_y_pool[rep % _param_y_pool.shape[0]])
                    except Exception:
                        # Fallback to iid if batch pool unavailable
                        perm = rng_np.permutation(len(y_phenotype))
                        y_perm = y_phenotype[perm]
                else:
                    perm = rng_np.permutation(len(y_phenotype))
                    y_perm = y_phenotype[perm]

                # Presence ~ permuted phenotype
                try:
                    post_p, _, conv_p = run_svi(
                        gene_model_logistic,
                        x_presence,
                        y_perm.astype(jnp.float32),
                        L_P,
                        args.mvn_jitter,
                        {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)},
                        num_steps=max(400, int(args.svi_steps // 2)),
                        step_size=args.svi_step_size,
                        posterior_samples=max(200, int(args.posterior_samples // 2)),
                        enable_early_stop=False,
                        window=args.svi_early_window,
                        tol=args.svi_early_tol,
                        min_steps=args.svi_min_steps,
                        grad_clip_norm=args.grad_clip_norm,
                        return_sites=["beta_pheno"],
                        rng_key_init=random.PRNGKey(_mix_seed(seed_base, 100 + rep)),
                        rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 200 + rep)),
                        vi_guide=args.vi_guide_presence,
                        model_family="logistic",
                        likelihood_power=args.likelihood_power,
                        elbo_name=args.elbo,
                        elbo_alpha=args.elbo_alpha,
                    )
                    b = jnp.asarray(post_p["beta_pheno"]).reshape(-1)
                    mean_b = float(jnp.mean(b)); sd_b = float(jnp.std(b))
                    gt = float(jnp.sum(b > 0)); lt = float(jnp.sum(b < 0)); eq = float(b.size - gt - lt)
                    denom = float(b.size + 1.0)
                    pr_gt0 = (gt + 0.5 * eq + 0.5) / denom
                    pr_lt0 = (lt + 0.5 * eq + 0.5) / denom
                    res_block = {
                        "bayes_two_sided": float(2 * min(pr_gt0, pr_lt0)),
                        "stat_abs_beta": abs(mean_b),
                        "stat_z_beta": (abs(mean_b) / max(sd_b, 1e-8)),
                    }
                    results["canary_null"]["presence"].append(res_block)
                    if perm_scheme == "clade" and 'block_map' in locals() and block_map:
                        try:
                            results["canary_null"]["presence_by_blocks"][str(_curr_blocks)].append(res_block)
                        except Exception:
                            pass
                except Exception:
                    results["canary_null"]["presence"].append({"error": "perm presence fit failed"})
                finally:
                    try:
                        del post_p
                    except Exception:
                        pass

                # Copy number ~ permuted phenotype
                if getattr(args, "run_count_models", True):
                    try:
                        cf_canary = count_family_eff if count_family_eff in ("poisson", "nb") else "nb"
                        count_model = gene_model_nb if cf_canary == "nb" else gene_model_poisson
                        sites = ["beta_pheno"] + (["overdisp_alpha"] if cf_canary == "nb" else [])
                        post_c, _, conv_c = run_svi(
                            count_model,
                            x_copynumber,
                            y_perm.astype(jnp.float32),
                            L_P,
                            args.mvn_jitter,
                            {"type": ("gaussian" if args.beta_prior == "gaussian" else args.beta_prior), "sd": float(args.beta_prior_sd)},
                            num_steps=max(400, int(args.svi_steps // 2)),
                            step_size=args.svi_step_size,
                            posterior_samples=max(200, int(args.posterior_samples // 2)),
                            enable_early_stop=False,
                            window=args.svi_early_window,
                            tol=args.svi_early_tol,
                            min_steps=args.svi_min_steps,
                            grad_clip_norm=args.grad_clip_norm,
                            return_sites=sites,
                            rng_key_init=random.PRNGKey(_mix_seed(seed_base, 300 + rep)),
                            rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 400 + rep)),
                            vi_guide=args.vi_guide_counts,
                            model_family=cf_canary,
                            likelihood_power=args.likelihood_power,
                            elbo_name=args.elbo,
                            elbo_alpha=args.elbo_alpha,
                        )
                        bc = jnp.asarray(post_c["beta_pheno"]).reshape(-1)
                        mean_bc = float(jnp.mean(bc)); sd_bc = float(jnp.std(bc))
                        gt = float(jnp.sum(bc > 0)); lt = float(jnp.sum(bc < 0)); eq = float(bc.size - gt - lt)
                        denom = float(bc.size + 1.0)
                        pr_gt0 = (gt + 0.5 * eq + 0.5) / denom
                        pr_lt0 = (lt + 0.5 * eq + 0.5) / denom
                        res_block2 = {
                            "bayes_two_sided": float(2 * min(pr_gt0, pr_lt0)),
                            "stat_abs_beta": abs(mean_bc),
                            "stat_z_beta": (abs(mean_bc) / max(sd_bc, 1e-8)),
                        }
                        results["canary_null"]["copynumber"].append(res_block2)
                        if perm_scheme == "clade" and 'block_map' in locals() and block_map:
                            try:
                                results["canary_null"]["copynumber_by_blocks"][str(_curr_blocks)].append(res_block2)
                            except Exception:
                                pass
                    except Exception:
                        results["canary_null"]["copynumber"].append({"error": "perm copy fit failed"})
                    finally:
                        try:
                            del post_c
                        except Exception:
                            pass
                # Periodically clear JAX executable caches to release host memory
                if (rep + 1) % 10 == 0:
                    try:
                        jax.clear_caches()
                    except Exception:
                        pass
                    _gc.collect()
        except Exception as e:
            results["canary_null_error"] = str(e)

        # Calibrate Bayesian tail probabilities using the canary pool (empirical CDF)
        try:
            def _empirical_p(obs, pool):
                try:
                    obs_f = float(obs)
                except Exception:
                    return float("nan")
                vals = []
                for d in pool or []:
                    if isinstance(d, dict) and ("bayes_two_sided" in d):
                        v = d.get("bayes_two_sided")
                        if v is not None and np.isfinite(v):
                            vals.append(float(v))
                if not vals or not np.isfinite(obs_f):
                    return float("nan")
                lt = sum(1 for v in vals if v < obs_f)
                eq = sum(1 for v in vals if v == obs_f)
                return (1.0 + lt + 0.5 * eq) / (1.0 + len(vals))

            if "gene_presence_enrichment" in results and "canary_null" in results:
                obs = results["gene_presence_enrichment"].get("bayes_two_sided")
                cal = _empirical_p(obs, results["canary_null"].get("presence", []))
                results["gene_presence_enrichment"]["bayes_two_sided_calibrated"] = cal
            if "gene_copynumber_enrichment" in results and "canary_null" in results:
                obs = results["gene_copynumber_enrichment"].get("bayes_two_sided")
                cal = _empirical_p(obs, results["canary_null"].get("copynumber", []))
                results["gene_copynumber_enrichment"]["bayes_two_sided_calibrated"] = cal
        except Exception:
            pass

    # Proactively clear JAX caches to release host memory after heavy work
    try:
        jax.clear_caches()
    except Exception:
        pass

    if args.run_node_tests:
        results["node_tests"] = []
        species_list_np = np.array(species_list)
        has_gene_indices = np.where(x_presence == 1)[0]

        if len(has_gene_indices) < args.min_clade_size * 2:
            results["node_tests_error"] = (
                "Not enough species with the gene to run node tests."
            )
        else:
            y_subset = y_phenotype[has_gene_indices]
            P_subset = P_reg[has_gene_indices][:, has_gene_indices]
            m_species = P_subset.shape[0]
            L_P_subset = jnp.linalg.cholesky(P_subset + 1e-6 * jnp.eye(m_species, dtype=P_subset.dtype))
            species_subset = species_list_np[has_gene_indices]

            # Helper traversals
            def _iter_nodes_postorder(tree):
                for nd in tree.postorder_node_iter():
                    if not nd.is_leaf():
                        yield nd

            def _iter_nodes_bfs(tree):
                from collections import deque
                dq = deque()
                if tree.seed_node is not None:
                    dq.append(tree.seed_node)
                while dq:
                    nd = dq.popleft()
                    if not nd.is_leaf():
                        yield nd
                        for ch in nd.child_node_iter():
                            dq.append(ch)

            # Choose traversal order
            order = (args.node_order if hasattr(args, "node_order") else "postorder")
            if order == "bfs":
                node_iter = _iter_nodes_bfs(gene_tree)
            else:
                node_iter = _iter_nodes_postorder(gene_tree)

            # Build candidate node list with optional prefilter scores
            node_count = 0
            total_nodes_seen = 0
            candidates = []
            for node in node_iter:
                node_count += 1
                total_nodes_seen += 1
                clade_species = get_species_for_node(node)
                n_in_clade = len(clade_species)
                if (
                    n_in_clade >= args.min_clade_size
                    and n_in_clade < len(species_subset) - args.min_clade_size
                ):
                    # Enforce basic balance to avoid degenerate tests
                    n_total = int(len(species_subset))
                    n_out = n_total - n_in_clade
                    if n_total <= 0:
                        continue
                    min_side = min(n_in_clade, n_out)
                    min_balance = max(0.0, min(0.5, float(getattr(args, "node_min_balance", 0.1))))
                    if (min_side / n_total) < min_balance:
                        continue
                    if args.node_prefilter:
                        mask = np.array([sp in clade_species for sp in species_subset], dtype=bool)
                        n1 = int(mask.sum())
                        n2 = int(mask.size - n1)
                        z_abs = 0.0
                        if n1 > 1 and n2 > 1:
                            y1 = np.asarray(y_subset)[mask]
                            y0 = np.asarray(y_subset)[~mask]
                            p1 = float(y1.mean()) if y1.size else 0.0
                            p0 = float(y0.mean()) if y0.size else 0.0
                            p = (p1 * n1 + p0 * n2) / float(n1 + n2)
                            denom = max(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2), 1e-8)
                            z_abs = float(abs((p1 - p0) / np.sqrt(denom)))
                        candidates.append({
                            "node_id": node_count,
                            "node_obj": node,
                            "clade_species": clade_species,
                            "n_in_clade": n_in_clade,
                            "score_abs_z": z_abs,
                        })
                    else:
                        candidates.append({
                            "node_id": node_count,
                            "node_obj": node,
                            "clade_species": clade_species,
                            "n_in_clade": n_in_clade,
                        })

            # Apply prefilter selection and ordering
            use_prefilter = args.node_prefilter or (hasattr(args, "node_order") and args.node_order == "score")
            if use_prefilter:
                if args.node_prefilter_min_abs_z > 0.0:
                    candidates = [c for c in candidates if c.get("score_abs_z", 0.0) >= args.node_prefilter_min_abs_z]
                candidates.sort(key=lambda c: c.get("score_abs_z", 0.0), reverse=True)
                if args.node_prefilter_topk and args.node_prefilter_topk > 0:
                    candidates = candidates[: args.node_prefilter_topk]
            elif hasattr(args, "node_order") and args.node_order == "random":
                pyrandom.shuffle(candidates)

            if args.verbose:
                print(f"[{args.orthogroup_id}] Node candidates after prefilter: {len(candidates)}", file=sys.stderr)

            # Initialize OG-level node summary
            results.setdefault("node_summary", {})
            results["node_summary"].update({
                "total_nodes_seen": int(total_nodes_seen),
                "candidates_after_balance": int(len(candidates)),
            })

            # Optional second-pass Laplace screening (logistic w/ ridge, no PMM) to refine candidates
            if getattr(args, "node_second_pass", None) == "laplace" and len(candidates) > 0:
                def _laplace_logistic_z(y_bin: np.ndarray, x_bin: np.ndarray, lam: float = 1.0):
                    # x_bin is clade membership (0/1); add intercept
                    X = np.column_stack([np.ones_like(x_bin, dtype=float), x_bin.astype(float)])
                    beta = np.zeros(2, dtype=float)
                    for _ in range(25):  # a few Newton steps
                        eta = X @ beta
                        # Stabilize sigmoid
                        eta = np.clip(eta, -20.0, 20.0)
                        p = 1.0 / (1.0 + np.exp(-eta))
                        W = p * (1.0 - p)
                        # Avoid degeneracy
                        if np.all(W < 1e-8):
                            break
                        # Hessian and gradient with ridge penalty (no penalty on intercept)
                        H = X.T @ (W[:, None] * X)
                        H[1, 1] += lam
                        g = X.T @ (y_bin - p)
                        g[1] -= lam * beta[1]
                        try:
                            step = np.linalg.solve(H, g)
                        except np.linalg.LinAlgError:
                            break
                        beta += step
                        if np.linalg.norm(step) < 1e-6:
                            break
                    # Approximate variance: inverse Hessian diagonal
                    try:
                        cov = np.linalg.inv(H)
                        se1 = float(np.sqrt(max(cov[1, 1], 1e-12)))
                    except np.linalg.LinAlgError:
                        se1 = float('inf')
                    z = float(beta[1] / se1) if se1 and np.isfinite(se1) else 0.0
                    return z

                for c in candidates:
                    mask = np.array([sp in c["clade_species"] for sp in species_subset], dtype=bool)
                    if mask.sum() <= 1 or mask.sum() >= (mask.size - 1):
                        c["laplace_abs_z"] = 0.0
                        continue
                    z = _laplace_logistic_z(np.asarray(y_subset, dtype=float), mask.astype(float), lam=1.0)
                    c["laplace_abs_z"] = abs(z)

                # Thresholds for second pass
                min_z2 = getattr(args, "node_second_pass_min_abs_z", 0.0)
                topk2 = getattr(args, "node_second_pass_topk", 0)
                if min_z2 and min_z2 > 0.0:
                    candidates = [c for c in candidates if c.get("laplace_abs_z", 0.0) >= min_z2]
                candidates.sort(key=lambda c: c.get("laplace_abs_z", 0.0), reverse=True)
                if topk2 and topk2 > 0:
                    candidates = candidates[: topk2]

                if args.verbose:
                    print(f"[{args.orthogroup_id}] Candidates after Laplace second-pass: {len(candidates)}", file=sys.stderr)

            # Precompute boolean masks for final candidate set (saves repeated membership checks)
            for c in candidates:
                if "mask" not in c:
                    c["mask"] = np.array([sp in c["clade_species"] for sp in species_subset], dtype=bool)

            # Vectorized logistic ridge screening (vmap) for speed, if enabled
            if getattr(args, "node_vmap_screen", False) and len(candidates) > 0:
                try:
                    masks_mat = np.stack([c["mask"].astype(np.float32) for c in candidates], axis=0)  # (M, n)
                    yf = np.asarray(y_subset, dtype=np.float32)  # (n,)
                    lam = 1.0
                    steps = 20

                    def _screen_batch(masks_mat, yf, lam, steps):
                        # Newton updates for batched 2-parameter logistic ridge
                        M, n = masks_mat.shape
                        beta0 = jnp.zeros((M,), dtype=jnp.float32)
                        beta1 = jnp.zeros((M,), dtype=jnp.float32)
                        x = masks_mat
                        y = jnp.broadcast_to(yf, (M, n))

                        def body_fn(_i, state):
                            b0, b1 = state
                            eta = jnp.clip(b0[:, None] + b1[:, None] * x, -20.0, 20.0)
                            p = 1.0 / (1.0 + jnp.exp(-eta))
                            W = p * (1.0 - p)
                            # Sums per mask
                            s_w = jnp.sum(W, axis=1)
                            s_wx = jnp.sum(W * x, axis=1)
                            s_wxx = jnp.sum(W * x * x, axis=1)
                            # Hessian components with ridge on slope
                            H00 = s_w
                            H01 = s_wx
                            H11 = s_wxx + lam
                            # Gradient with ridge penalty on slope
                            r = (y - p)
                            g0 = jnp.sum(r, axis=1)
                            g1 = jnp.sum(r * x, axis=1) - lam * b1
                            # Solve 2x2
                            det = H00 * H11 - H01 * H01 + 1e-12
                            invH00 = H11 / det
                            invH01 = -H01 / det
                            invH11 = H00 / det
                            step0 = invH00 * g0 + invH01 * g1
                            step1 = invH01 * g0 + invH11 * g1
                            return (b0 + step0, b1 + step1)

                        b0, b1 = jax.lax.fori_loop(0, steps, body_fn, (beta0, beta1))
                        # Compute SE for slope from inv Hessian
                        eta = jnp.clip(b0[:, None] + b1[:, None] * x, -20.0, 20.0)
                        p = 1.0 / (1.0 + jnp.exp(-eta))
                        W = p * (1.0 - p)
                        s_w = jnp.sum(W, axis=1)
                        s_wx = jnp.sum(W * x, axis=1)
                        s_wxx = jnp.sum(W * x * x, axis=1)
                        H00 = s_w
                        H01 = s_wx
                        H11 = s_wxx + lam
                        det = H00 * H11 - H01 * H01 + 1e-12
                        invH11 = H00 / det
                        se1 = jnp.sqrt(jnp.maximum(invH11, 1e-12))
                        z = b1 / se1
                        return z

                    z_batched = _screen_batch(jnp.asarray(masks_mat), jnp.asarray(yf), lam, steps)
                    z_abs = np.asarray(np.abs(z_batched))
                    for c, zval in zip(candidates, z_abs):
                        c["vmap_abs_z"] = float(zval)
                    # Apply thresholds
                    minz = float(getattr(args, "node_vmap_min_abs_z", 0.0) or 0.0)
                    if minz > 0.0:
                        candidates = [c for c in candidates if c.get("vmap_abs_z", 0.0) >= minz]
                    topk = int(getattr(args, "node_vmap_topk", 0) or 0)
                    if topk > 0 and len(candidates) > topk:
                        candidates.sort(key=lambda c: c.get("vmap_abs_z", 0.0), reverse=True)
                        candidates = candidates[:topk]
                    results["node_summary"]["after_vmap_screen"] = int(len(candidates))
                except Exception:
                    pass
            # Map parent relationships for warm-starts (if parent is also a candidate)
            obj_to_id = {c["node_obj"]: c["node_id"] for c in candidates}
            for c in candidates:
                p = getattr(c["node_obj"], "parent_node", None)
                c["parent_id"] = obj_to_id.get(p) if p is not None else None

            # Compute depth (distance from root) for optional by-depth parallelization
            id_to_cand = {c["node_id"]: c for c in candidates}
            for c in candidates:
                depth = 0
                pid = c.get("parent_id")
                # Limit iteration depth defensively
                while pid is not None and depth < 10000:
                    parent = id_to_cand.get(pid)
                    if parent is None:
                        break
                    pid = parent.get("parent_id")
                    depth += 1
                c["depth"] = depth

            # Run tests serially or in parallel based on CLI flags
            use_parallel = (getattr(args, "node_parallel_workers", 0) or 0) > 0

            # Helper: heuristic init from mask
            def _heuristic_init_from_mask(y_bin: jnp.ndarray | np.ndarray, mask_bool: np.ndarray) -> dict | None:
                try:
                    y_np = np.asarray(y_bin, dtype=float)
                    m = np.asarray(mask_bool, dtype=bool)
                    n1 = int(m.sum())
                    n2 = int((~m).sum())
                    if n1 > 0 and n2 > 0:
                        p1 = float(y_np[m].mean())
                        p0 = float(y_np[~m].mean())
                        eps = 1e-3
                        def _logit(p):
                            p = min(max(p, eps), 1.0 - eps)
                            return np.log(p / (1.0 - p))
                        beta0 = _logit(p1) - _logit(p0)
                        return {"intercept": 0.0, "beta_gene": float(np.clip(beta0, -5.0, 5.0)), "phylo_var": 0.5}
                except Exception:
                    pass
                return None

            if not use_parallel:
                # Original serial execution with optional tqdm-based progress
                tests_run = 0
                hits_found = 0
                no_hit_streak = 0
                parent_means = {}
                try:
                    from tqdm import tqdm as _tqdm  # type: ignore
                    _use_tqdm = sys.stderr.isatty() or sys.stdout.isatty()
                except Exception:
                    _tqdm = None
                    _use_tqdm = False
                iterator = candidates
                if _use_tqdm and _tqdm is not None:
                    iterator = _tqdm(candidates, desc=f"{args.orthogroup_id} node tests", file=sys.stderr)
                for cand in iterator:
                    if args.max_node_tests and tests_run >= args.max_node_tests:
                        break
                    n_in_clade = cand["n_in_clade"]
                    mask = cand.get("mask")
                    clade_membership = jnp.array(mask.astype(np.int32))
                    msum = int(jnp.sum(clade_membership))
                    if msum <= 1 or msum >= (clade_membership.size - 1):
                        continue
                    if getattr(args, "node_require_both_classes", True):
                        y_in = np.asarray(y_subset)[mask]
                        y_out = np.asarray(y_subset)[~mask]
                        pos_in = int(np.sum(y_in == 1))
                        neg_in = int(np.sum(y_in == 0))
                        pos_out = int(np.sum(y_out == 1))
                        neg_out = int(np.sum(y_out == 0))
                        min_pos = max(0, int(args.node_min_pos_per_side))
                        if pos_in < min_pos or pos_out < min_pos or neg_in < 1 or neg_out < 1:
                            continue
                    node_test_result = {"node_id": cand.get("node_id"), "n_in_clade": n_in_clade}
                    try:
                        node_steps = int(args.node_svi_steps or args.svi_steps)
                        node_samples = int(args.node_posterior_samples or args.posterior_samples)
                        init_locs = None
                        pid = cand.get("parent_id")
                        if pid is not None and pid in parent_means:
                            pm = parent_means[pid]
                            init_locs = {
                                "intercept": 0.0,
                                "beta_gene": float(np.clip(pm.get("beta_gene", 0.0), -5.0, 5.0)),
                                "phylo_var": max(1e-3, float(pm.get("phylo_var", 0.5))),
                            }
                        else:
                            init_locs = _heuristic_init_from_mask(y_subset, mask)
                        # Deterministic per-node RNGs in sequential mode
                        _node_seed = int(seed_base ^ (int(cand.get("node_id")) * 0x9E3779B1)) & 0xFFFFFFFF
                        posterior_node, final_elbo_node, conv_node = run_svi(
                            phenotype_model_logistic,
                            y_subset,
                            clade_membership,
                            L_P_subset,
                            args.mvn_jitter,
                            num_steps=node_steps,
                            step_size=args.svi_step_size,
                            posterior_samples=node_samples,
                            return_sites=["beta_gene", "phylo_var"],
                            enable_early_stop=args.svi_early_stop,
                            window=args.svi_early_window,
                            tol=args.svi_early_tol,
                            min_steps=args.svi_min_steps,
                            grad_clip_norm=args.grad_clip_norm,
                            init_locs=init_locs,
                            rng_key_init=random.PRNGKey(_node_seed),
                            rng_key_predictive=random.PRNGKey(_node_seed ^ 0x85EBCA6B),
                        )
                        node_test_result["clade_effect"] = float(jnp.mean(posterior_node["beta_gene"]))
                        (node_test_result["clade_ci_low"], node_test_result["clade_ci_high"]) = jnp.percentile(
                            posterior_node["beta_gene"], jnp.array([2.5, 97.5])
                        )
                        or_point = float(jnp.exp(node_test_result["clade_effect"]))
                        or_samples = jnp.exp(posterior_node["beta_gene"])
                        or_low, or_high = jnp.percentile(or_samples, jnp.array([2.5, 97.5]))
                        node_test_result["clade_odds_ratio"] = float(jnp.mean(or_samples))
                        node_test_result["clade_or_point"] = or_point
                        node_test_result["clade_or_ci_low"] = float(or_low)
                        node_test_result["clade_or_ci_high"] = float(or_high)
                        phylo_var_mean = float(jnp.mean(posterior_node["phylo_var"]))
                        node_test_result["clade_phylo_var"] = phylo_var_mean
                        pr_gt0, pr_lt0 = _smoothed_tail_probs(posterior_node["beta_gene"])
                        node_test_result["clade_post_pr_gt0"] = pr_gt0
                        node_test_result["clade_post_pr_lt0"] = pr_lt0
                        node_test_result["clade_bayes_two_sided"] = float(2 * min(pr_gt0, pr_lt0))
                        node_test_result["clade_final_elbo"] = final_elbo_node
                        node_test_result["convergence"] = conv_node
                        parent_means[cand.get("node_id")] = {
                            "beta_gene": float(jnp.mean(posterior_node["beta_gene"])) ,
                            "phylo_var": phylo_var_mean,
                        }
                    except Exception as e:
                        msg = str(e)
                        if args.oom_recovery and any(tok in msg.lower() for tok in ["out of memory", "resource exhausted"]):
                            try:
                                rfac = max(min(args.oom_recovery_factor, 0.9), 0.1)
                                node_steps2 = max(int(node_steps * rfac), 100)
                                node_samples2 = max(int(node_samples * rfac), 100)
                                print(
                                    f"[{args.orthogroup_id}] OOM during node {cand.get('node_id')}, retrying with steps={node_steps2}, samples={node_samples2}",
                                    file=sys.stderr,
                                )
                                posterior_node, final_elbo_node, conv_node = run_svi(
                                    phenotype_model_logistic,
                                    y_subset,
                                    clade_membership,
                                    L_P_subset,
                                    args.mvn_jitter,
                                    num_steps=node_steps2,
                                    step_size=args.svi_step_size,
                                    posterior_samples=node_samples2,
                                    return_sites=["beta_gene", "phylo_var"],
                                    enable_early_stop=args.svi_early_stop,
                                    window=args.svi_early_window,
                                    tol=args.svi_early_tol,
                                    min_steps=args.svi_min_steps,
                                    grad_clip_norm=args.grad_clip_norm,
                                    rng_key_init=random.PRNGKey((_node_seed ^ 0x27D4EB2D) & 0xFFFFFFFF),
                                    rng_key_predictive=random.PRNGKey((_node_seed ^ 0x165667B1) & 0xFFFFFFFF),
                                )
                            except Exception as e2:
                                node_test_result["error"] = f"primary: {msg}; retry: {e2}"
                        else:
                            node_test_result["error"] = msg
                    results["node_tests"].append(node_test_result)
                    tests_run += 1
                    if args.clear_caches_every and tests_run % args.clear_caches_every == 0:
                        try:
                            jax.clear_caches()
                        except Exception:
                            pass
                    p_two_sided = node_test_result.get("clade_bayes_two_sided")
                    if p_two_sided is not None and p_two_sided < args.node_early_stop_p:
                        hits_found += 1
                        no_hit_streak = 0
                    else:
                        no_hit_streak += 1
                    if (
                        args.node_early_stop
                        and args.node_early_stop_patience > 0
                        and no_hit_streak >= args.node_early_stop_patience
                    ):
                        results["node_tests_early_stopped"] = True
                        results["node_tests_hits"] = hits_found
                        results["node_tests_run"] = tests_run
                        results["node_tests_early_stop_params"] = {
                            "p_threshold": args.node_early_stop_p,
                            "patience": args.node_early_stop_patience,
                        }
                        print(
                            f"[{args.orthogroup_id}] Early-stopped node tests after {tests_run} nodes with no hits (p < {args.node_early_stop_p}).",
                            file=sys.stderr,
                        )
                        break
                # Finalize OG-level node summary (serial path)
                try:
                    results.setdefault("node_summary", {})
                    results["node_summary"].update({
                        "tested": int(tests_run),
                        "hits_p_lt": float(args.node_early_stop_p),
                        "hits": int(hits_found),
                        "early_stopped": bool(results.get("node_tests_early_stopped", False)),
                    })
                    ps = [nd.get("clade_bayes_two_sided") for nd in (results.get("node_tests") or []) if isinstance(nd, dict) and nd.get("clade_bayes_two_sided") is not None]
                    if ps:
                        arr = np.asarray(ps, dtype=float)
                        results["node_summary"]["min_two_sided"] = float(np.nanmin(arr))
                        results["node_summary"]["median_two_sided"] = float(np.nanmedian(arr))
                except Exception:
                    pass

            else:
                # Parallel execution via ProcessPoolExecutor
                import multiprocessing as _mp
                from concurrent.futures import ProcessPoolExecutor, as_completed
                try:
                    _mp.set_start_method("spawn", force=False)
                except RuntimeError:
                    pass

                # Worker initializer: sets context and JAX threads
                # Use top-level worker functions to avoid pickling local closures

                # Order by chosen parallel mode
                if args.node_parallel_mode == "by_depth":
                    depths = sorted(set(c.get("depth", 0) for c in candidates))
                    groups = [[c for c in candidates if c.get("depth", 0) == d] for d in depths]
                else:
                    groups = [candidates]

                tests_run = 0
                hits_found = 0
                no_hit_streak = 0
                parent_means: dict[int, dict] = {}
                total_nodes = sum(len(g) for g in groups)
                # tqdm if interactive
                pbar = None
                try:
                    from tqdm import tqdm as _tqdm  # type: ignore
                    if sys.stderr.isatty() or sys.stdout.isatty():
                        pbar = _tqdm(total=total_nodes, desc=f"{args.orthogroup_id} node tests", file=sys.stderr)
                except Exception:
                    pbar = None

                with ProcessPoolExecutor(max_workers=int(args.node_parallel_workers),
                                         initializer=_node_worker_init,
                                         initargs=(
                                             np.asarray(y_subset),
                                             np.asarray(L_P_subset),
                                             float(args.mvn_jitter),
                                             float(args.svi_step_size),
                                             int(args.node_svi_steps or args.svi_steps),
                                             int(args.svi_min_steps),
                                             bool(args.svi_early_stop),
                                             int(args.svi_early_window),
                                             float(args.svi_early_tol),
                                             float(args.grad_clip_norm),
                                             int(args.threads or 1),
                                             int(seed_base),
                                         )) as ex:
                    for group in groups:
                        if args.max_node_tests and tests_run >= args.max_node_tests:
                            break
                        # Submit in batches
                        bs = max(1, int(args.node_batch_size))
                        for i in range(0, len(group), bs):
                            if args.max_node_tests and tests_run >= args.max_node_tests:
                                break
                            batch = group[i:i+bs]
                            futures = []
                            for cand in batch:
                                if args.max_node_tests and (tests_run + len(futures)) >= args.max_node_tests:
                                    break
                                mask = cand.get("mask")
                                msum = int(np.sum(mask.astype(np.int32)))
                                if msum <= 1 or msum >= (mask.size - 1):
                                    continue
                                if getattr(args, "node_require_both_classes", True):
                                    y_in = np.asarray(y_subset)[mask]
                                    y_out = np.asarray(y_subset)[~mask]
                                    pos_in = int(np.sum(y_in == 1))
                                    neg_in = int(np.sum(y_in == 0))
                                    pos_out = int(np.sum(y_out == 1))
                                    neg_out = int(np.sum(y_out == 0))
                                    min_pos = max(0, int(args.node_min_pos_per_side))
                                    if pos_in < min_pos or pos_out < min_pos or neg_in < 1 or neg_out < 1:
                                        continue
                                init_locs = None
                                if args.node_parallel_mode == "by_depth":
                                    pid = cand.get("parent_id")
                                    if pid is not None and pid in parent_means:
                                        pm = parent_means[pid]
                                        init_locs = {
                                            "intercept": 0.0,
                                            "beta_gene": float(np.clip(pm.get("beta_gene", 0.0), -5.0, 5.0)),
                                            "phylo_var": max(1e-3, float(pm.get("phylo_var", 0.5))),
                                        }
                                if init_locs is None:
                                    init_locs = _heuristic_init_from_mask(y_subset, mask)
                                futures.append((
                                    cand,
                                    ex.submit(
                                        _node_worker_eval,
                                        int(cand.get("node_id")),
                                        np.asarray(mask, dtype=bool),
                                        init_locs,
                                        int(args.node_posterior_samples or args.posterior_samples),
                                    ),
                                ))

                            for cand, fut in futures:
                                res = fut.result()
                                node_test_result = {"node_id": cand.get("node_id"), "n_in_clade": cand.get("n_in_clade")}
                                if res.get("ok"):
                                    node_test_result["clade_effect"] = res["beta_mean"]
                                    node_test_result["clade_ci_low"], node_test_result["clade_ci_high"] = res["beta_ci"]
                                    node_test_result["clade_odds_ratio"] = res["or_mean"]
                                    node_test_result["clade_or_point"] = float(np.exp(res["beta_mean"]))
                                    node_test_result["clade_or_ci_low"], node_test_result["clade_or_ci_high"] = res["or_ci"]
                                    node_test_result["clade_phylo_var"] = res["phylo_var_mean"]
                                    if "beta_sd" in res:
                                        node_test_result["clade_beta_sd"] = float(res["beta_sd"])
                                    if "stat_z_beta" in res:
                                        node_test_result["clade_z_beta"] = float(res["stat_z_beta"])
                                    pr_gt0 = float(res.get("pr_gt0")) if "pr_gt0" in res else 0.5
                                    pr_lt0 = float(res.get("pr_lt0")) if "pr_lt0" in res else 1.0 - pr_gt0
                                    node_test_result["clade_post_pr_gt0"] = pr_gt0
                                    node_test_result["clade_post_pr_lt0"] = pr_lt0
                                    node_test_result["clade_bayes_two_sided"] = float(2 * min(pr_gt0, pr_lt0))
                                    node_test_result["clade_final_elbo"] = res["final_elbo"]
                                    node_test_result["convergence"] = res["conv"]
                                    parent_means[cand.get("node_id")] = {
                                        "beta_gene": res["beta_mean"],
                                        "phylo_var": res["phylo_var_mean"],
                                    }
                                else:
                                    node_test_result["error"] = res.get("error", "unknown")

                                results["node_tests"].append(node_test_result)
                                tests_run += 1
                                if pbar is not None:
                                    pbar.update(1)
                                elif args.progress_every and (tests_run % int(args.progress_every) == 0):
                                    print(f"[{args.orthogroup_id}] Completed {tests_run}/{total_nodes} node tests", file=sys.stderr)

                                # Early stop
                                p_two_sided = node_test_result.get("clade_bayes_two_sided")
                                if p_two_sided is not None and p_two_sided < args.node_early_stop_p:
                                    hits_found += 1
                                    no_hit_streak = 0
                                else:
                                    no_hit_streak += 1
                                if (
                                    args.node_early_stop
                                    and args.node_early_stop_patience > 0
                                    and no_hit_streak >= args.node_early_stop_patience
                                ):
                                    results["node_tests_early_stopped"] = True
                                    results["node_tests_hits"] = hits_found
                                    results["node_tests_run"] = tests_run
                                    results["node_tests_early_stop_params"] = {
                                        "p_threshold": args.node_early_stop_p,
                                        "patience": args.node_early_stop_patience,
                                    }
                                    print(
                                        f"[{args.orthogroup_id}] Early-stopped node tests after {tests_run} nodes with no hits (p < {args.node_early_stop_p}).",
                                        file=sys.stderr,
                                    )
                                    break
                        if results.get("node_tests_early_stopped"):
                            break
                # Close progress bar if used
                try:
                    if 'pbar' in locals() and pbar is not None:
                        pbar.close()
                except Exception:
                    pass

            # Optional: node-level canary permutations on a small random subset
            try:
                if int(getattr(args, "node_canary_permutes", 0)) > 0 and len(candidates) > 0:
                    rng_np = np.random.default_rng(seed_base ^ 0xDEADBEEF)
                    sample_size = min(int(args.node_canary_sample), len(candidates))
                    sel = rng_np.choice(len(candidates), size=sample_size, replace=False)
                    sel_masks = [candidates[i]["mask"] for i in sel]
                    canary_pvals: list[float] = []
                    canary_zbeta: list[float] = []
                    repeats = int(args.node_canary_permutes)
                    node_steps = max(200, int((args.node_svi_steps or args.svi_steps) // 2))
                    node_samples = max(200, int((args.node_posterior_samples or args.posterior_samples) // 2))
                    for rep in range(repeats):
                        perm = rng_np.permutation(len(y_subset))
                        y_perm = y_subset[perm]
                        for j, mask in enumerate(sel_masks):
                            clade_membership = jnp.array(mask.astype(np.int32))
                            try:
                                posterior_node, _, _ = run_svi(
                                    phenotype_model_logistic,
                                    y_perm,
                                    clade_membership,
                                    L_P_subset,
                                    args.mvn_jitter,
                                    num_steps=node_steps,
                                    step_size=args.svi_step_size,
                                    posterior_samples=node_samples,
                                    return_sites=["beta_gene"],
                                    enable_early_stop=args.svi_early_stop,
                                    window=args.svi_early_window,
                                    tol=args.svi_early_tol,
                                    min_steps=args.svi_min_steps,
                                    grad_clip_norm=args.grad_clip_norm,
                                    rng_key_init=random.PRNGKey(_mix_seed(seed_base, 10000 + rep * 131 + j)),
                                    rng_key_predictive=random.PRNGKey(_mix_seed(seed_base, 20000 + rep * 137 + j)),
                                )
                                b = jnp.asarray(posterior_node["beta_gene"]).reshape(-1)
                                pr_gt0, pr_lt0 = _smoothed_tail_probs(b)
                                canary_pvals.append(float(2 * min(pr_gt0, pr_lt0)))
                                try:
                                    m = float(jnp.mean(b)); s = float(jnp.std(b))
                                    canary_zbeta.append(float(abs(m) / max(s, 1e-8)))
                                except Exception:
                                    pass
                            except Exception:
                                continue
                    if canary_pvals:
                        payload = {"pvals": canary_pvals, "repeats": repeats, "sampled_nodes": sample_size}
                        if canary_zbeta:
                            payload["zbeta"] = canary_zbeta
                        results["node_canary_null"] = payload
            except Exception:
                pass

    # Attach environment and input fingerprints, then write atomically
    try:
        import numpyro as _npyr
        import jax as _jax
        import jaxlib as _jaxlib
        import numpy as _np
        import pandas as _pd
        import platform as _plat
    except Exception:
        _npyr = _jax = _jaxlib = _np = _pd = _plat = None

    results["environment"] = {
        "python": sys.version.split()[0],
        "platform": (_plat.platform() if _plat else None),
        "numpyro": getattr(_npyr, "__version__", None),
        "jax": getattr(_jax, "__version__", None),
        "jaxlib": getattr(_jaxlib, "__version__", None),
        "numpy": getattr(_np, "__version__", None),
        "pandas": getattr(_pd, "__version__", None),
    }

    try:
        import hashlib as _hashlib
        fp_payload = {
            "species_list": species_list,
            "y_phenotype": list(map(int, list(np.asarray(y_phenotype).tolist()))),
            "x_presence_sum": int(jnp.sum(x_presence)),
            "x_copynumber_sum": int(jnp.sum(x_copynumber)),
            "n_species": len(species_list),
            "species_list_file": args.species_list,
            "cov_matrix_file": args.cov_matrix,
            "phenotype_file": args.phenotype_file,
            "phenotype_column": args.phenotype_column,
            "gene_tree_file": gene_tree_file,
        }
        fp_json = json.dumps(fp_payload, sort_keys=True).encode("utf-8")
        results["input_fingerprint"] = {
            "sha256": _hashlib.sha256(fp_json).hexdigest(),
            "summary": {
                "n_species": fp_payload["n_species"],
                "presence_sum": fp_payload["x_presence_sum"],
                "copynumber_sum": fp_payload["x_copynumber_sum"],
            },
        }
    except Exception:
        pass

    tmp_path = output_file + ".part"
    with open(tmp_path, "w") as fh:
        json.dump(results, fh, default=float)
    os.replace(tmp_path, output_file)


if __name__ == "__main__":
    main()
