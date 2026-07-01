import numpy as np
import pytest

from orthoglmm import solver_utils as utils


def _padding_input(**overrides):
    defaults = {
        "offset": None,
        "covariates": None,
        "weights": None,
        "pad_to_n": None,
    }
    return utils.SolverPaddingInput(**(defaults | overrides))


def test_assemble_design_matrix_combines_busco_and_covariates():
    phenotype = np.array([1.0, 0.0, 1.0])
    busco = np.array([0.9, 0.8, 0.7])
    covariates = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    x, cov = utils.assemble_design_matrix(
        phenotype, busco_completeness=busco, extra_covariates=covariates
    )

    np.testing.assert_allclose(x, phenotype)
    np.testing.assert_allclose(cov, np.column_stack([busco, covariates]))

    with pytest.raises(ValueError, match="busco_completeness length"):
        utils.assemble_design_matrix(phenotype, busco_completeness=np.ones(2))
    with pytest.raises(ValueError, match="covariates shape"):
        utils.assemble_design_matrix(phenotype, extra_covariates=np.ones((2, 2)))


def test_array_content_cache_key_is_content_based_for_same_shape_arrays():
    first = np.array([[1.0, 2.0], [3.0, 4.0]])
    same = first.copy(order="F")
    different = np.array([[1.0, 2.0], [3.0, 4.1]])

    first_arr, first_key = utils._array_content_cache_key(first)
    same_arr, same_key = utils._array_content_cache_key(same)
    _different_arr, different_key = utils._array_content_cache_key(different)

    assert first_arr.flags.c_contiguous
    assert same_arr.flags.c_contiguous
    assert first_key == same_key
    assert first_key != different_key


def test_pad_inputs_for_solver_extends_arrays_and_masks_padding():
    x, y, p_cov, offset, covariates, weights, mask = utils._pad_inputs_for_solver(
        _padding_input(
            x=np.array([1.0, 2.0]),
            y=np.array([0.0, 1.0]),
            P_cov=np.array([[1.0, 0.2], [0.2, 1.0]]),
            offset=np.array([0.5, 0.6]),
            covariates=np.array([[3.0], [4.0]]),
            weights=np.array([1.0, 2.0]),
            pad_to_n=4,
        )
    )

    np.testing.assert_allclose(x, [1.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(y, [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(offset, [0.5, 0.6, 0.0, 0.0])
    np.testing.assert_allclose(weights, [1.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(covariates, [[3.0], [4.0], [0.0], [0.0]])
    np.testing.assert_allclose(mask, [1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(p_cov[:2, :2], [[1.0, 0.2], [0.2, 1.0]])
    np.testing.assert_allclose(np.diag(p_cov)[2:], [1.0, 1.0])

    with pytest.raises(ValueError, match="smaller than current"):
        utils._pad_inputs_for_solver(
            _padding_input(
                x=np.ones(3),
                y=np.ones(3),
                P_cov=np.eye(3),
                pad_to_n=2,
            )
        )


def test_safe_jax_input_helpers_validate_shapes():
    np.testing.assert_allclose(np.asarray(utils._safe_offset(None, 2)), [0.0, 0.0])
    np.testing.assert_allclose(np.asarray(utils._safe_mask(None, 2)), [1.0, 1.0])
    np.testing.assert_allclose(np.asarray(utils._safe_weights(None, 2)), [1.0, 1.0])
    cov, n_cov = utils._safe_covariates(np.array([1.0, 2.0]), 2)
    assert n_cov == 1
    np.testing.assert_allclose(np.asarray(cov), [[1.0], [2.0]])

    with pytest.raises(ValueError, match="offset shape"):
        utils._safe_offset(np.ones(3), 2)
    with pytest.raises(ValueError, match="mask shape"):
        utils._safe_mask(np.ones(3), 2)
    with pytest.raises(ValueError, match="weights shape"):
        utils._safe_weights(np.ones(3), 2)
    with pytest.raises(ValueError, match="covariates shape"):
        utils._safe_covariates(np.ones((3, 1)), 2)


def test_bridge_weights_cache_and_identity_disable_path():
    utils._BRIDGE_INVERSE_CACHE.clear()
    cov = np.eye(4)
    y = np.array([0.0, 1.0, np.nan, 1.0])

    weights = utils.get_bridge_weights(y, cov, r2_disable=0.0)
    repeated = utils.get_bridge_weights(1.0 - np.nan_to_num(y, nan=0.5), cov)

    np.testing.assert_allclose(weights, np.ones(4))
    assert len(utils._BRIDGE_INVERSE_CACHE) == 1
    assert np.all(np.isfinite(repeated))
    assert np.all(repeated >= 1.0)


def test_neff_and_rho_helpers_handle_identity_and_low_sample_guard():
    identity = np.eye(5)
    assert utils.calculate_neff_from_cov(identity) == pytest.approx(5.0, rel=1e-5)
    assert utils.find_optimal_rho(identity, target_neff=3.0) == 0.0
    assert utils.find_optimal_rho(np.eye(3), target_neff=5.0) == 1.0


def test_calculate_neff_handles_numerical_failures_without_swallowing_interrupts(
    monkeypatch,
):
    monkeypatch.setattr(
        utils,
        "_calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(ValueError("singular")),
    )
    assert np.isnan(utils.calculate_neff_from_cov(np.eye(2)))

    monkeypatch.setattr(
        utils,
        "_calculate_neff_from_cholesky",
        lambda _chol: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        utils.calculate_neff_from_cov(np.eye(2))
