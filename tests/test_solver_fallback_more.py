import numpy as np
from hypothesis import given, settings, strategies as st

from orthoglmm.solver_fallback import _warm_start, solve_ridge_fallback


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_solve_ridge_fallback_gaussian_zero_x_beta_zero(data):
    n = data.draw(st.integers(min_value=5, max_value=80))
    x = np.zeros(n, dtype=float)
    y = np.array(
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

    out = solve_ridge_fallback(x, y, family="gaussian", ridge_lambda=0.5)
    assert out.get("method") == "fallback_ridge"
    assert np.isfinite(out.get("beta"))
    assert np.isfinite(out.get("se_beta"))
    assert abs(out.get("beta")) < 1e-9


def test_warm_start_handles_constant_bernoulli_response():
    warm = _warm_start(np.arange(6, dtype=float), np.ones(6, dtype=float), "bernoulli")
    assert warm.shape == (2,)
    assert np.all(np.isfinite(warm))
    assert warm[0] > 0
    assert abs(warm[1]) < 1e-12


def test_warm_start_gaussian_matches_least_squares():
    x = np.linspace(-2.0, 2.0, 9)
    y = 1.5 - 0.75 * x
    warm = _warm_start(x, y, "gaussian")
    assert np.allclose(warm, [1.5, -0.75], atol=1e-10)
