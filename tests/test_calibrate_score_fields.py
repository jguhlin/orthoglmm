from __future__ import annotations

from argparse import Namespace

import numpy as np
import pandas as pd

from orthoglmm.calibrate_score_fields import add_observed_score_fields


def _args(**overrides):
    values = {
        "count_matrix": "counts.tsv",
        "matrix_cache": None,
        "gene_tree_list": None,
        "gene_tree_glob": None,
        "ridge_lambda": 0.1,
        "neff_threshold": 10.0,
        "bridge_scale": 1.0,
        "bridge_r2_disable": 0.9,
        "max_pql_dim": 512,
        "pval_adds_batch_size": 10,
    }
    values.update(overrides)
    return Namespace(**values)


def _design(**_kwargs):
    return np.array([0.0, 1.0, 0.0]), None, None


def _mode_responses(_og_id, predictor, _args):
    presence, copy_number = predictor
    return {
        "presence_absence": (presence, "bernoulli"),
        "copy_number": (copy_number, "poisson"),
    }


def test_add_observed_score_fields_adds_score_columns_for_requested_pairs():
    out = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2"],
            "test_mode": ["presence_absence", "copy_number", "presence_absence"],
        }
    )
    prep = {"species_list": ["A", "B", "C"], "phenotype": np.array([0.0, 1.0, 0.0])}

    def iter_batches(_args, _species_list, wanted_ids, *, batch_size):
        assert wanted_ids == {"OG1", "OG2"}
        assert batch_size == 10
        yield [
            ("OG1", (np.array([1, 0, 1]), np.array([2, 0, 1]))),
            ("OG2", (np.array([0, 1, 0]), np.array([0, 2, 0]))),
        ]

    def fake_batch(_x_pheno, features, **kwargs):
        assert kwargs["feature_families"] in (["bernoulli", "bernoulli"], ["poisson"])
        return [
            {
                "beta": float(i + 1),
                "se_beta": 0.5,
                "z_beta": float(i + 2),
                "p_value": 0.05,
                "score_p_spa": 0.04,
                "score_spa_status": "ok",
                "score_spa_iterations": 3,
                "success": True,
            }
            for i in range(features.shape[0])
        ]

    scored = add_observed_score_fields(
        out,
        prep=prep,
        args=_args(),
        feature_matrix_paths_for_args=lambda _args: (None, None),
        cached_solver_design=_design,
        iter_predictor_batches=iter_batches,
        mode_responses_for_predictor=_mode_responses,
        solve_reverse_score_batch_fn=fake_batch,
    )

    assert scored["score_status"].tolist() == ["ok", "ok", "ok"]
    assert scored["score_spa_status"].tolist() == ["ok", "ok", "ok"]
    assert scored["score_spa_iterations"].tolist() == [3, 3, 3]
    assert np.isfinite(scored["score_z"]).all()


def test_add_observed_score_fields_marks_missing_source():
    out = pd.DataFrame({"orthogroup_id": ["OG1"], "test_mode": ["presence_absence"]})
    scored = add_observed_score_fields(
        out,
        prep={"species_list": ["A"], "phenotype": np.array([1.0])},
        args=_args(count_matrix=None),
        feature_matrix_paths_for_args=lambda _args: (None, None),
        cached_solver_design=_design,
        iter_predictor_batches=lambda *_args, **_kwargs: [],
        mode_responses_for_predictor=_mode_responses,
        solve_reverse_score_batch_fn=lambda *_args, **_kwargs: [],
    )

    assert scored["score_status"].tolist() == ["feature_source_missing"]


def test_add_observed_score_fields_records_batch_errors():
    out = pd.DataFrame({"orthogroup_id": ["OG1"], "test_mode": ["presence_absence"]})
    prep = {"species_list": ["A", "B"], "phenotype": np.array([0.0, 1.0])}

    def iter_batches(*_args, **_kwargs):
        yield [("OG1", (np.array([1, 0]), np.array([1, 0])))]

    def fail_batch(*_args, **_kwargs):
        raise RuntimeError("synthetic")

    scored = add_observed_score_fields(
        out,
        prep=prep,
        args=_args(),
        feature_matrix_paths_for_args=lambda _args: (None, None),
        cached_solver_design=_design,
        iter_predictor_batches=iter_batches,
        mode_responses_for_predictor=_mode_responses,
        solve_reverse_score_batch_fn=fail_batch,
    )

    assert scored["score_status"].tolist() == ["error:RuntimeError"]
    assert np.isnan(scored["score_z"].iloc[0])
