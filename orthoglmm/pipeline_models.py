"""Model and inference utilities for the OrthoGLMM pipeline.

This module isolates the numpyro models and the shared SVI runner so the
entrypoint script (`pipeline.py`) can stay thin and easier to test.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import (
    AutoNormal,
    AutoLowRankMultivariateNormal,
    AutoGuideList,
)
from numpyro import handlers
from numpyro.infer.initialization import init_to_value


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------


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


# -----------------------------------------------------------------------------
# SVI runner
# -----------------------------------------------------------------------------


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
    """Run SVI with early stopping and ergonomic defaults.

    vi_guide: 'meanfield' or 'lowrank:k' (k=int) to control guide structure.
    model_family: label like 'logistic','poisson','nb','zinb' (informational only).
    likelihood_power: scale factor in (0,1] for observed likelihood terms.
    elbo_name: 'trace' or 'renyi' (if available), elbo_alpha for Renyi.
    """

    def _build_guide(guide_spec: str, mdl):
        base_meanfield = AutoNormal(mdl, init_loc_fn=init_to_value(values=init_locs)) if init_locs else AutoNormal(mdl)
        if isinstance(guide_spec, str) and guide_spec.startswith("lowrank:"):
            try:
                k = int(str(guide_spec).split(":", 1)[1])
            except Exception:
                k = 8
            global_names = [
                "intercept",
                "beta_pheno",
                "phylo_var",
                "overdisp_alpha",
                "intercept_zi",
                "beta_zi",
            ]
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


# -----------------------------------------------------------------------------
# Model Definitions
# -----------------------------------------------------------------------------


def _beta_prior(beta_cfg: dict | None):
    if beta_cfg and beta_cfg.get("type") == "gaussian":
        return dist.Normal(0, float(beta_cfg.get("sd", 0.5)))
    if beta_cfg and beta_cfg.get("type") == "hs":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        return dist.Normal(0, jnp.clip(tau * lam, 1e-6, 10.0))
    if beta_cfg and beta_cfg.get("type") == "hs-reg":
        tau = numpyro.sample("hs_tau", dist.HalfCauchy(1.0))
        lam = numpyro.sample("hs_lambda", dist.HalfCauchy(1.0))
        c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 8.0))
        scale_reg = jnp.sqrt((c2 * lam**2) / (c2 + (tau**2) * (lam**2)))
        return dist.Normal(0, jnp.clip(tau * scale_reg, 1e-6, 10.0))
    return dist.Normal(0, 1.0)


def gene_model_logistic(y_gene, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Models gene presence (y_gene) as a function of a phenotype (x_pheno)."""
    n_species = y_gene.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", _beta_prior(beta_cfg))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_pheno * beta_pheno + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_gene)


def gene_model_poisson(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Models gene counts (y_counts) as a function of a phenotype (x_pheno)."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", _beta_prior(beta_cfg))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_rate = intercept + x_pheno * beta_pheno + phylo_effects
    rate = jnp.exp(jnp.clip(log_rate, -20.0, 20.0))
    numpyro.sample("y", dist.Poisson(rate), obs=y_counts)


def gene_model_nb(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Negative Binomial (Gamma-Poisson) PMM for counts with overdispersion."""
    n_species = y_counts.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", _beta_prior(beta_cfg))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_mu = intercept + x_pheno * beta_pheno + phylo_effects
    mu = jnp.exp(jnp.clip(log_mu, -20.0, 20.0))
    k_conc = numpyro.sample("overdisp_concentration", dist.Gamma(2.0, 1.0))
    numpyro.deterministic("overdisp_alpha", 1.0 / (k_conc + 1e-8))
    numpyro.sample("y", dist.NegativeBinomial2(mean=mu, concentration=k_conc), obs=y_counts)


def gene_model_zinb(y_counts, x_pheno, L_P, jitter: float = 1e-3, beta_cfg: dict | None = None):
    """Zero-Inflated Negative Binomial with phylogenetic random effects on the count mean."""
    n = y_counts.shape[0] if y_counts is not None else x_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_pheno = numpyro.sample("beta_pheno", _beta_prior(beta_cfg))
    phylo_var = numpyro.sample("phylo_var", dist.HalfNormal(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    log_mu = intercept + x_pheno * beta_pheno + phylo_effects
    mu = jnp.exp(jnp.clip(log_mu, -20.0, 20.0))
    k_conc = numpyro.sample("overdisp_concentration", dist.Gamma(2.0, 1.0))
    overdisp_alpha = 1.0 / (k_conc + 1e-8)
    numpyro.deterministic("overdisp_alpha", overdisp_alpha)

    intercept_zi = numpyro.sample("intercept_zi", dist.Normal(0, 5.0))
    beta_zi = numpyro.sample("beta_zi", _beta_prior(beta_cfg))
    logit_pi = intercept_zi + x_pheno * beta_zi
    pi = jax.nn.sigmoid(jnp.clip(logit_pi, -20.0, 20.0))

    if y_counts is None:
        z = numpyro.sample("z_zero", dist.Bernoulli(probs=pi))
        y_nb = numpyro.sample("y_nb", dist.NegativeBinomial2(mean=mu, concentration=k_conc))
        numpyro.sample("y", dist.Delta(jnp.where(z == 1, 0, y_nb)), obs=None)
        return

    log_prob_zero = jnp.log(pi + 1e-9)
    log_prob_nb = dist.NegativeBinomial2(mean=mu, concentration=k_conc).log_prob(y_counts)
    mixture_log_prob = jnp.logaddexp(log_prob_zero, jnp.log1p(-pi + 1e-9) + log_prob_nb)
    numpyro.factor("y", jnp.sum(mixture_log_prob))


def phenotype_model_logistic(y_pheno, x_gene, L_P, jitter: float = 1e-3):
    """Inverse model: phenotype ~ gene presence."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    beta_gene = numpyro.sample("beta_gene", dist.Normal(0, 1.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + x_gene * beta_gene + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def phenotype_model_logistic_null(y_pheno, L_P, jitter: float = 1e-3):
    """Null version without gene predictor (for permutation calibration)."""
    n_species = y_pheno.shape[0]
    intercept = numpyro.sample("intercept", dist.Normal(0, 5.0))
    phylo_var = numpyro.sample("phylo_var", dist.HalfCauchy(1.0))
    eps1 = numpyro.sample("eps1", dist.Normal(0, 1).expand([n_species]).to_event(1))
    eps2 = numpyro.sample("eps2", dist.Normal(0, 1).expand([n_species]).to_event(1))
    phylo_effects = jnp.sqrt(phylo_var + 1e-12) * (L_P @ eps1) + jnp.sqrt(jitter + 1e-12) * eps2
    mu = intercept + phylo_effects
    numpyro.sample("y", dist.BernoulliLogits(mu), obs=y_pheno)


def _refine_beta_variance(
    model,
    model_args_tuple,
    vi_means: dict,
    beta_name: str = "beta_pheno",
    likelihood_power: float = 1.0,
) -> float:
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


__all__ = [
    "run_svi",
    "_smoothed_tail_probs",
    "gene_model_logistic",
    "gene_model_poisson",
    "gene_model_nb",
    "gene_model_zinb",
    "phenotype_model_logistic",
    "phenotype_model_logistic_null",
    "_refine_beta_variance",
]
