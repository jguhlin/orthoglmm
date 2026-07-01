from __future__ import annotations

from argparse import Namespace

import numpy as np

from orthoglmm_script_impl import run_solver_on_real_data as module


def _args(**overrides):
    values = {
        "auto_rho": False,
        "max_nodes": 2,
        "min_clade_size": 1,
        "neff_threshold": 10.0,
        "no_nodes": False,
        "rho": 0.4,
        "ridge": 0.1,
    }
    values.update(overrides)
    return Namespace(**values)


def _fit_context(**overrides) -> module.FitContext:
    species_list = ["A", "B", "C", "D"]
    values = {
        "args": _args(),
        "species_list": species_list,
        "species_arr": np.asarray(species_list),
        "phylo_cov": np.eye(4),
        "phenotype": np.array([0.0, 1.0, 0.0, 1.0]),
        "gc_covariate": np.array([-1.0, -0.5, 0.5, 1.0]),
        "pc_covariates": None,
    }
    values.update(overrides)
    return module.FitContext(**values)


def test_result_row_preserves_output_schema_and_extra_fields():
    row = module._result_row(
        module.ResultContext(
            og_id="OG1",
            model="node",
            rho=0.3,
            ridge_lambda=0.2,
            extra={"node_id": 7},
        ),
        {
            "alpha": 0.1,
            "beta": 0.5,
            "beta_gc": -0.2,
            "wald_p": 0.04,
            "rho_used": 0.8,
            "method": "ridge",
        },
    )

    assert row["orthogroup_id"] == "OG1"
    assert row["model"] == "node"
    assert row["p_value"] == 0.04
    assert row["rho_blend"] == 0.8
    assert row["ridge_lambda"] == 0.2
    assert row["node_id"] == 7


def test_ridge_main_se_returns_nan_for_singular_unpenalized_hessian():
    X = np.ones((3, 3), dtype=float)
    weights = np.ones(3, dtype=float)

    assert np.isnan(module._ridge_main_se(X, weights, ridge_lambda=0.0))
    assert np.isfinite(module._ridge_main_se(X, weights, ridge_lambda=0.1))


def test_fit_main_records_emits_presence_and_all_zero_copy_rows(monkeypatch):
    calls = []

    def fake_ridge(X, y, *, family, ridge_lambda, method_tag):
        calls.append((X.copy(), y.copy(), family, ridge_lambda, method_tag))
        return {
            "beta": 1.0,
            "beta_gc": 0.1,
            "se_beta": 0.2,
            "wald_p": 0.03,
            "method": method_tag,
        }

    monkeypatch.setattr(module, "_ridge_with_gc", fake_ridge)
    context = _fit_context()

    records = module._fit_main_records(
        "OG1",
        np.array([0.0, 1.0, 0.0, 1.0]),
        np.zeros(4),
        context,
        rho_full=0.4,
    )

    assert [row["model"] for row in records] == ["presence", "copynumber"]
    assert records[0]["method"] == "ridge_with_gc_presence"
    assert records[1]["method"] == "all_zero_copy"
    assert len(calls) == 1
    assert calls[0][2] == "bernoulli"


def test_fit_node_records_skips_small_gene_masks():
    context = _fit_context()

    records = module._fit_node_records(
        "OG1",
        tree=object(),
        gene_mask=np.array([True, False, True, False]),
        context=context,
    )

    assert records == []
