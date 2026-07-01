import math

import pytest

from orthoglmm.solver_types import (
    ElasticSolverResult,
    SolverOptions,
    SolverResult,
    _ci_from_beta,
    solver_effect_fields,
)


def test_solver_options_defaults_capture_stable_solver_policy():
    opts = SolverOptions()

    assert opts.solver_backend == "auto"
    assert opts.max_pql_dim == 512
    assert opts.use_firth is True
    assert opts.firth_policy == "always"
    assert opts.use_rint_poisson is True


def test_ci_from_beta_returns_wald_interval_and_odds_ratio():
    beta_low, beta_high, odds_mid, odds_low, odds_high = _ci_from_beta(0.0, 1.0)

    assert beta_low == pytest.approx(-1.959963984540054)
    assert beta_high == pytest.approx(1.959963984540054)
    assert odds_mid == pytest.approx(1.0)
    assert odds_low < odds_mid < odds_high


@pytest.mark.parametrize(
    ("beta", "se"),
    [(math.nan, 1.0), (1.0, math.nan), (1.0, 0.0), (1.0, -0.5)],
)
def test_ci_from_beta_returns_nan_tuple_for_invalid_inputs(beta, se):
    assert all(math.isnan(value) for value in _ci_from_beta(beta, se))


def test_solver_effect_fields_adds_interval_and_odds_ratio_fields():
    fields = solver_effect_fields(
        alpha=0.1,
        beta=0.2,
        sigma_phylo=0.3,
        se_beta=0.4,
        z_beta=0.5,
        wald_p=0.6,
    )

    assert fields["alpha"] == 0.1
    assert fields["beta"] == 0.2
    assert fields["sigma_phylo"] == 0.3
    assert fields["se_beta"] == 0.4
    assert fields["z_beta"] == 0.5
    assert fields["wald_p"] == 0.6
    assert fields["beta_ci_low"] < fields["beta_ci_high"]
    assert fields["odds_ratio_ci_low"] < fields["odds_ratio"]
    assert fields["odds_ratio"] < fields["odds_ratio_ci_high"]


def test_solver_result_dataclasses_keep_elastic_fields():
    base = SolverResult(
        alpha=0.1,
        beta=0.2,
        sigma_phylo=0.3,
        se_beta=0.4,
        z_beta=0.5,
        wald_p=0.6,
        beta_ci_low=-0.1,
        beta_ci_high=0.7,
        odds_ratio=1.2,
        odds_ratio_ci_low=0.9,
        odds_ratio_ci_high=1.7,
        neff=8.0,
        success=True,
        converged=True,
        max_grad=0.01,
        n_iter=3,
        fun=1.5,
        hessian_ok=True,
        message="ok",
    )
    elastic = ElasticSolverResult(
        **base.__dict__,
        branch_scalars=[0.0, 0.1],
        branch_stretch_factors=[1.0, 1.105],
        branch_penalty=0.2,
        branch_summary={"max_abs_log_scalar": 0.1},
    )

    assert elastic.beta == base.beta
    assert elastic.branch_scalars == [0.0, 0.1]
    assert elastic.branch_summary["max_abs_log_scalar"] == 0.1
