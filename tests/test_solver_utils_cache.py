import numpy as np

from orthoglmm.solver_utils import _BRIDGE_INVERSE_CACHE, get_bridge_weights


def test_bridge_inverse_cache_reuses_covariance_factor():
    _BRIDGE_INVERSE_CACHE.clear()
    cov = 0.2 * np.ones((5, 5)) + 0.8 * np.eye(5)
    y = np.array([0, 1, 0, 1, 0], dtype=float)
    first = get_bridge_weights(y, cov)
    second = get_bridge_weights(1.0 - y, cov)

    assert len(_BRIDGE_INVERSE_CACHE) == 1
    assert np.all(np.isfinite(first))
    assert np.all(np.isfinite(second))


def test_bridge_inverse_cache_distinguishes_same_shape_covariances():
    _BRIDGE_INVERSE_CACHE.clear()
    y = np.array([0, 1, 0, 1, 0], dtype=float)
    cov1 = 0.2 * np.ones((5, 5)) + 0.8 * np.eye(5)
    cov2 = 0.4 * np.ones((5, 5)) + 0.6 * np.eye(5)

    w1 = get_bridge_weights(y, cov1)
    w2 = get_bridge_weights(y, cov2)
    w1_repeat = get_bridge_weights(1.0 - y, cov1.copy())

    assert len(_BRIDGE_INVERSE_CACHE) == 2
    assert np.all(np.isfinite(w1))
    assert np.all(np.isfinite(w2))
    assert np.all(np.isfinite(w1_repeat))
