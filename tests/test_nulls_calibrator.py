import numpy as np

from orthoglmm.nulls import isotonic_decreasing_fit, apply_isotonic_calibrator, mid_p_upper


def test_isotonic_decreasing_fit_monotone_and_breakpoints():
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([0.9, 0.7, 0.8, 0.4, 0.2], dtype=float)
    zx, zy = isotonic_decreasing_fit(x, y)
    # should be non-increasing
    assert np.all(np.diff(zy) <= 1e-12)
    # compressed length less than or equal original
    assert len(zx) <= len(x)
    # interpolation respects ends
    z_interp = apply_isotonic_calibrator(np.array([1, 5], dtype=float), {"z": zx, "p": zy})
    assert np.isclose(z_interp[0], zy[0])
    assert np.isclose(z_interp[-1], zy[-1])


def test_mid_p_upper_matches_manual_count():
    pool = [0.1, 0.2, 0.2, 0.5]
    obs = 0.2
    p = mid_p_upper(obs, pool)
    gt = 1  # only 0.5 greater
    eq = 2  # two equal to 0.2
    expected = (1 + gt + 0.5 * eq) / (1 + len(pool))
    assert np.isclose(p, expected)
