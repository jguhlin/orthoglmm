from __future__ import annotations

import math

import numpy as np

from orthoglmm.statistics import (
    bh_fdr,
    lambda_gc_from_p,
    two_sided_p_from_z,
    valid_p_mask,
)


def test_valid_p_mask_defines_invalid_and_boundary_values():
    values = np.array([np.nan, np.inf, -np.inf, -0.1, 0.0, 0.5, 1.0, 1.1])

    mask = valid_p_mask(values)

    np.testing.assert_array_equal(
        mask,
        [False, False, False, False, True, True, True, False],
    )


def test_bh_fdr_preserves_invalid_p_values_and_adjusts_valid_subset():
    pvals = np.array([np.nan, -0.2, 0.01, 1.0, 0.04, np.inf])

    out = bh_fdr(pvals)

    assert np.isnan(out[0])
    assert np.isnan(out[1])
    assert np.isnan(out[5])
    np.testing.assert_allclose(out[[2, 4, 3]], [0.03, 0.06, 1.0])


def test_two_sided_p_from_z_matches_independent_erfc_formula():
    z = np.array([-2.0, 0.0, 3.0, np.nan])

    out = two_sided_p_from_z(z)

    expected = np.array(
        [
            math.erfc(2.0 / math.sqrt(2.0)),
            1.0,
            math.erfc(3.0 / math.sqrt(2.0)),
            np.nan,
        ]
    )
    np.testing.assert_allclose(out[:3], expected[:3], rtol=0, atol=1e-15)
    assert np.isnan(out[3])


def test_lambda_gc_from_p_ignores_invalid_values_and_zeros():
    pvals = np.array([0.5, 0.25, 0.0, np.nan, np.inf, -1.0, 1.2])

    lam = lambda_gc_from_p(pvals)

    assert np.isfinite(lam)
    assert lam > 0.0
