"""Normalize solver results into genome-wide output rows."""

from __future__ import annotations

import numpy as np


def finite_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def effect_direction(effect: object, z_score: object = None) -> str:
    value = finite_float(effect)
    if not np.isfinite(value):
        value = finite_float(z_score)
    if not np.isfinite(value):
        return "unknown"
    if value > 0:
        return "enriched"
    if value < 0:
        return "depleted"
    return "neutral"


def response_summary_fields(
    response: np.ndarray | None,
    phenotype: np.ndarray | None,
    *,
    n_eff: object,
    neff_threshold: float | None,
) -> dict[str, object]:
    if response is None:
        return {}
    arr = np.asarray(response, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    finite_values = arr[finite]
    n_species = int(arr.size)
    n_present = int(np.sum(finite_values > 0.0))
    n_absent = int(finite_values.size - n_present)
    finite_fraction = float(np.mean(finite)) if finite.size else float("nan")
    out: dict[str, object] = {
        "n_species": n_species,
        "feature_prevalence": (
            float(np.mean(finite_values > 0.0)) if finite_values.size else float("nan")
        ),
        "copy_number_mean": (
            float(np.mean(finite_values)) if finite_values.size else float("nan")
        ),
        "copy_number_variance": (
            float(np.var(finite_values)) if finite_values.size else float("nan")
        ),
        "finite_response_fraction": finite_fraction,
        "too_rare": bool(n_present < 2),
        "nearly_fixed": bool(n_absent < 2),
        "high_missingness": bool(
            np.isfinite(finite_fraction) and finite_fraction < 0.8
        ),
    }
    if phenotype is not None:
        pheno = np.asarray(phenotype, dtype=float).reshape(-1)
        pheno_finite = pheno[np.isfinite(pheno)]
        out["n_trait_positive"] = int(np.sum(pheno_finite > 0.5))
        out["n_trait_negative"] = int(np.sum(pheno_finite <= 0.5))
    n_eff_value = finite_float(n_eff)
    out["low_effective_sample"] = bool(
        neff_threshold is not None
        and np.isfinite(n_eff_value)
        and n_eff_value < float(neff_threshold)
    )
    return out


def solver_failure_flags(res_w: dict) -> tuple[bool, bool, object]:
    z_score = res_w.get("z_beta")
    wald_p = res_w.get("wald_p")
    converged = res_w.get("converged")
    derived_solver_failed = not (
        np.isfinite(finite_float(z_score)) and np.isfinite(finite_float(wald_p))
    )
    solver_failed = bool(res_w.get("solver_failed", derived_solver_failed))
    convergence_warning = bool(res_w.get("convergence_warning", converged is False))
    return solver_failed, convergence_warning, converged


def solver_convergence_status(
    res_w: dict,
    *,
    solver_failed: bool,
    convergence_warning: bool,
    converged: object,
) -> str:
    status = res_w.get("convergence_status")
    if status is not None:
        return str(status)
    if solver_failed:
        return "failed"
    if convergence_warning:
        return "warning"
    if converged is True:
        return "converged"
    return "unknown"


def solver_model_family(test_mode: str, family: str | None) -> str:
    if family is not None:
        return family
    mode_lower = str(test_mode).lower()
    if "presence" in mode_lower:
        return "bernoulli"
    if any(token in mode_lower for token in ("copy", "count", "number")):
        return "poisson"
    return "unknown"


def failed_solver_result_fields(
    *,
    error: str,
    method: str,
    sigma_phylo: float,
    diagnostics: dict | None = None,
    n_input_observations: int | None = None,
    n_solver_observations: int | None = None,
    n_solver_dropped_nonfinite: int | None = None,
) -> dict[str, object]:
    """Return the common schema for an invalid or failed solver result."""

    if diagnostics is not None:
        n_input_observations = int(diagnostics["n_input_observations"])
        n_solver_observations = int(diagnostics["n_solver_observations"])
        n_solver_dropped_nonfinite = int(diagnostics["n_solver_dropped_nonfinite"])
    return {
        "beta": float("nan"),
        "se_beta": float("nan"),
        "z_beta": float("nan"),
        "wald_p": float("nan"),
        "p_value": float("nan"),
        "sigma_phylo": float(sigma_phylo),
        "converged": False,
        "success": False,
        "max_grad": float("nan"),
        "n_iter": 0,
        "fun": float("nan"),
        "hessian_ok": False,
        "method": method,
        "error": error,
        "n_input_observations": int(n_input_observations or 0),
        "n_solver_observations": int(n_solver_observations or 0),
        "n_solver_dropped_nonfinite": int(n_solver_dropped_nonfinite or 0),
    }


def apply_feature_metadata_defaults(
    row: dict,
    *,
    feature_metadata: dict | None,
    orthogroup_id: str,
) -> None:
    if feature_metadata:
        for key, value in feature_metadata.items():
            if key != "feature_id":
                row.setdefault(key, value)
    row.setdefault("feature_type", "orthogroup")
    row.setdefault("parent_orthogroup_id", orthogroup_id)


def solver_result_row(
    *,
    orthogroup_id: str,
    test_mode: str,
    predictor_source: str,
    use_pc: bool,
    weights_used: np.ndarray | None,
    res_w: dict,
    res_uw: dict,
    feature_metadata: dict | None = None,
    response: np.ndarray | None = None,
    phenotype: np.ndarray | None = None,
    family: str | None = None,
    neff_threshold: float | None = None,
) -> dict:
    """Normalize one solver response into the genome-wide stats schema."""

    beta = res_w.get("beta")
    z_score = res_w.get("z_beta")
    wald_p = res_w.get("wald_p")
    solver_failed, convergence_warning, converged = solver_failure_flags(res_w)
    convergence_status = solver_convergence_status(
        res_w,
        solver_failed=solver_failed,
        convergence_warning=convergence_warning,
        converged=converged,
    )
    testable = bool(res_w.get("testable", not solver_failed))
    row = {
        "orthogroup_id": orthogroup_id,
        "feature_id": orthogroup_id,
        "test_mode": test_mode,
        "model_family": solver_model_family(test_mode, family),
        "predictor_source": predictor_source,
        "solver_model": res_w.get("method", "pc_ridge" if use_pc else "weighted_ridge"),
        "beta": beta,
        "effect": beta,
        "direction": effect_direction(beta, z_score),
        "se": res_w.get("se_beta"),
        "z_score": z_score,
        "wald_p": wald_p,
        "converged": converged,
        "convergence_status": convergence_status,
        "testable": testable,
        "solver_failed": bool(solver_failed),
        "convergence_warning": bool(convergence_warning),
        "n_eff": res_w.get("n_eff"),
        "rho_used": res_w.get("rho_used"),
        "z_score_weighted": z_score,
        "z_score_unweighted": res_uw.get("z_beta"),
        "bridge_applied": bool(weights_used is not None),
        "solver_method": res_w.get("solver_method"),
        "solver_iterations": res_w.get("solver_iterations"),
        "solver_condition": res_w.get("solver_condition"),
        "response_transform": res_w.get("transform"),
        "n_input_observations": res_w.get("n_input_observations"),
        "n_solver_observations": res_w.get("n_solver_observations"),
        "n_solver_dropped_nonfinite": res_w.get("n_solver_dropped_nonfinite"),
        "solver_error": res_w.get("error"),
        "solver_note": res_w.get("note"),
        "screen_backend": res_w.get("screen_backend"),
        "screen_trait_family": res_w.get("screen_trait_family"),
        "screen_feature_family": res_w.get("screen_feature_family"),
        "screen_statistic": res_w.get("screen_statistic"),
        "screen_feature_standardized": res_w.get("screen_feature_standardized"),
    }
    row.update(
        response_summary_fields(
            response,
            phenotype,
            n_eff=res_w.get("n_eff"),
            neff_threshold=neff_threshold,
        )
    )
    apply_feature_metadata_defaults(
        row,
        feature_metadata=feature_metadata,
        orthogroup_id=orthogroup_id,
    )
    return row
