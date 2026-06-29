from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from orthoglmm.solver_screen import solve_reverse_score, solve_reverse_score_batch


def test_reverse_score_gaussian_matches_explicit_intercept_only_formula():
    trait = np.array([0.0, 1.0, 2.0, 3.0])
    feature = np.array([0.0, 0.0, 1.0, 1.0])

    out = solve_reverse_score(
        trait,
        feature,
        covariates=None,
        sample_weight=None,
        ridge_lambda=0.0,
        trait_family="gaussian",
        feature_family="bernoulli",
    )

    z = (feature - feature.mean()) / feature.std()
    resid = trait - trait.mean()
    info = float(np.dot(z, z))
    sigma2 = float(np.dot(resid, resid) / (trait.size - 1))
    score = float(np.dot(z, resid))
    expected_z = score / math.sqrt(sigma2 * info)
    expected_beta = score / info
    expected_se = math.sqrt(sigma2 / info)

    assert out["method"] == "reverse_score"
    assert out["screen_trait_family"] == "gaussian"
    assert out["screen_feature_standardized"] is True
    assert out["beta"] == pytest.approx(expected_beta)
    assert out["se_beta"] == pytest.approx(expected_se)
    assert out["z_beta"] == pytest.approx(expected_z)
    assert 0.0 <= out["wald_p"] <= 1.0


def test_reverse_score_binary_trait_detects_positive_association():
    trait = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    feature = np.array([0, 0, 1, 0, 1, 1], dtype=float)

    out = solve_reverse_score(
        trait,
        feature,
        covariates=None,
        sample_weight=None,
        ridge_lambda=0.0,
        trait_family="bernoulli",
        feature_family="bernoulli",
    )

    assert out["screen_trait_family"] == "bernoulli"
    assert out["z_beta"] > 0
    assert out["beta"] > 0
    assert 0.0 <= out["wald_p"] <= 1.0
    assert out["solver_condition"] == "screen_score"


def test_reverse_score_reports_constant_feature_as_untestable():
    out = solve_reverse_score(
        np.array([0, 1, 0, 1], dtype=float),
        np.ones(4, dtype=float),
        trait_family="bernoulli",
    )

    assert out["solver_condition"] == "not_testable_constant_feature"
    assert out["solver_method"] == "reverse_score"
    assert out["z_beta"] == 0.0
    assert out["wald_p"] == 1.0
    assert out["testable"] is False
    assert out["solver_failed"] is False
    assert out["convergence_status"] == "not_testable"
    assert "constant" in out["note"]


def test_reverse_score_batch_matches_scalar_path_for_finite_rows():
    trait = np.array([0, 0, 1, 1, 1, 0], dtype=float)
    covariates = np.array([[0.0], [0.2], [0.4], [0.5], [0.7], [1.0]])
    features = np.array(
        [
            [0, 0, 1, 0, 1, 1],
            [1, 2, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=float,
    )
    families = ["bernoulli", "poisson", "bernoulli"]

    scalar = [
        solve_reverse_score(
            trait,
            row,
            covariates=covariates,
            ridge_lambda=0.1,
            trait_family="bernoulli",
            feature_family=family,
        )
        for row, family in zip(features, families)
    ]
    batch = solve_reverse_score_batch(
        trait,
        features,
        covariates=covariates,
        ridge_lambda=0.1,
        trait_family="bernoulli",
        feature_families=families,
    )

    assert len(batch) == len(scalar)
    for scalar_row, batch_row in zip(scalar, batch):
        assert batch_row["solver_condition"] == scalar_row["solver_condition"]
        assert batch_row.get("screen_feature_family") == scalar_row.get(
            "screen_feature_family"
        )
        for key in ("beta", "se_beta", "z_beta", "wald_p", "score_p_spa"):
            if np.isfinite(scalar_row[key]):
                assert batch_row[key] == pytest.approx(scalar_row[key])
            else:
                assert np.isnan(batch_row[key])
        assert batch_row["score_spa_status"] == scalar_row["score_spa_status"]


def test_reverse_score_spa_is_reported_for_binary_trait():
    trait = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=float)
    feature = np.array([0, 0, 1, 0, 1, 1, 2, 0], dtype=float)

    out = solve_reverse_score(
        trait,
        feature,
        trait_family="bernoulli",
        feature_family="poisson",
    )

    assert out["score_spa_status"] in {"ok", "normal_fallback_near_mean", "ok_boundary"}
    assert 0.0 <= out["score_p_spa"] <= 1.0
    assert out["score_spa_iterations"] >= 0


def test_reverse_score_spa_not_applicable_for_gaussian_trait():
    out = solve_reverse_score(
        np.array([0.2, 1.1, 0.7, 2.0, 1.8], dtype=float),
        np.array([0, 0, 1, 1, 2], dtype=float),
        trait_family="gaussian",
    )

    assert np.isnan(out["score_p_spa"])
    assert out["score_spa_status"] == "not_applicable_trait_family"


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.integers(min_value=0, max_value=1), min_size=8, max_size=24),
    st.lists(st.integers(min_value=0, max_value=4), min_size=8, max_size=24),
)
def test_reverse_score_spa_hypothesis_valid_p_range(trait_vals, feature_vals):
    n = min(len(trait_vals), len(feature_vals))
    trait = np.asarray(trait_vals[:n], dtype=float)
    feature = np.asarray(feature_vals[:n], dtype=float)
    if np.unique(trait).size < 2 or np.unique(feature).size < 2:
        return

    out = solve_reverse_score(
        trait,
        feature,
        trait_family="bernoulli",
        feature_family="poisson",
    )

    if out["score_spa_status"] in {"ok", "normal_fallback_near_mean", "ok_boundary"}:
        assert np.isfinite(out["score_p_spa"])
        assert 0.0 <= out["score_p_spa"] <= 1.0
