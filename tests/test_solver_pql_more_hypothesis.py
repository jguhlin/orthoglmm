import jax.numpy as jnp
import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.solver_pql import LinearPredictorInput, _linear_predictor, _pql_loss


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_linear_predictor_mask_zero_zeros_random_effect(data):
    n = data.draw(st.integers(min_value=1, max_value=20))
    x = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-5, max_value=5
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    offset = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    cov = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-3, max_value=3
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    covariates = cov.reshape(-1, 1)
    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)

    alpha = 0.5
    beta = -1.25
    gamma = np.array([0.7], dtype=float)
    log_sigma = 0.1
    u_raw = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    params = np.concatenate([[alpha, beta], gamma, [log_sigma], u_raw])

    pred = np.asarray(
        _linear_predictor(
            jnp.array(params),
            LinearPredictorInput(
                x_pheno=jnp.array(x),
                offset=jnp.array(offset),
                covariates=jnp.array(covariates),
                L_phylo=jnp.array(L),
                mask=jnp.array(mask),
            ),
        ),
        dtype=float,
    )

    expected = alpha + beta * x + offset + covariates @ gamma
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-10)


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_pql_loss_independent_of_y_when_mask_zero(data):
    n = data.draw(st.integers(min_value=1, max_value=15))
    x = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    y1 = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    y2 = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-2, max_value=2
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )

    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)
    offset = np.zeros(n, dtype=float)
    weights = np.ones(n, dtype=float)

    alpha = 0.1
    beta = 0.2
    log_sigma = -0.3
    u_raw = np.array(
        data.draw(
            st.lists(
                st.floats(
                    allow_nan=False, allow_infinity=False, min_value=-1, max_value=1
                ),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=float,
    )
    params = np.concatenate([[alpha, beta], [log_sigma], u_raw])

    loss1 = _pql_loss(
        jnp.array(params),
        jnp.array(x),
        jnp.array(y1),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )
    loss2 = _pql_loss(
        jnp.array(params),
        jnp.array(x),
        jnp.array(y2),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )

    np.testing.assert_allclose(
        np.array(loss1, dtype=float), np.array(loss2, dtype=float), rtol=0, atol=1e-12
    )


@settings(max_examples=120, deadline=None)
@given(st.data())
def test_pql_loss_ridge_penalty_increases_with_beta(data):
    n = data.draw(st.integers(min_value=1, max_value=10))
    x = np.zeros(n, dtype=float)
    y = np.zeros(n, dtype=float)
    L = np.eye(n, dtype=float)
    mask = np.zeros(n, dtype=float)
    offset = np.zeros(n, dtype=float)
    weights = np.ones(n, dtype=float)

    beta_small = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=-0.5, max_value=0.5)
    )
    beta_large = beta_small + np.sign(beta_small if beta_small != 0 else 1.0) * 1.0

    alpha = 0.0
    log_sigma = 0.0
    u_raw = np.zeros(n, dtype=float)

    params_small = np.concatenate([[alpha, beta_small], [log_sigma], u_raw])
    params_large = np.concatenate([[alpha, beta_large], [log_sigma], u_raw])

    loss_small = _pql_loss(
        jnp.array(params_small),
        jnp.array(x),
        jnp.array(y),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )
    loss_large = _pql_loss(
        jnp.array(params_large),
        jnp.array(x),
        jnp.array(y),
        jnp.array(L),
        jnp.array(offset),
        jnp.array(mask),
        None,
        jnp.array(weights),
        0.25,
        0.25,
        0.25,
        "gaussian",
        False,
    )

    assert float(loss_large) > float(loss_small)
