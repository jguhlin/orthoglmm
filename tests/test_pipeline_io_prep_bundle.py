import numpy as np
import pytest

from orthoglmm.pipeline_io import (
    compute_bridge_weights,
    load_prep_bundle,
    prepare_trait_inputs,
    validate_prep_bundle,
)


def test_load_prep_bundle_normalizes_partial_and_invalid_values(tmp_path):
    prep_path = tmp_path / "prep_partial.npz"
    np.savez(
        prep_path,
        phylo_cov=np.eye(2),
        phenotype=np.array([1.0, 0.0]),
        covariates=np.empty((2, 0)),
        bridge_weights=np.array([]),
        n_eff=np.array(["not-a-number"], dtype=object),
    )

    prep = load_prep_bundle(prep_path)

    assert "species_list" not in prep
    assert prep["covariates"] is None
    assert prep["bridge_weights"] is None
    assert np.isnan(prep["n_eff"])

    with pytest.raises(ValueError, match="species_list"):
        validate_prep_bundle(prep)

    empty_scalar_path = tmp_path / "prep_empty_scalar.npz"
    np.savez(
        empty_scalar_path,
        species_list=np.array(["A", "B"]),
        phylo_cov=np.eye(2),
        phenotype=np.array([1.0, 0.0]),
        n_eff=np.array([]),
    )
    empty_scalar = load_prep_bundle(empty_scalar_path)
    assert np.isnan(empty_scalar["n_eff"])

    prep["species_list"] = ["A", "B"]
    validate_prep_bundle(prep)

    prep["phenotype"] = np.array([1.0])
    with pytest.raises(ValueError, match="Mismatch between phenotype length"):
        validate_prep_bundle(prep)


def test_prepare_trait_inputs_with_covariates_and_bridge_fallback(
    tmp_path, monkeypatch
):
    (tmp_path / "species.txt").write_text("A_a\nB_b\nC_c\n", encoding="utf-8")
    (tmp_path / "cov.txt").write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
    (tmp_path / "pheno.csv").write_text(
        "Species,Pheno,BUSCO,GC\nA_a,yes,95,0.40\nB_b,no,80,0.55\nC_c,yes,90,0.60\n",
        encoding="utf-8",
    )

    import orthoglmm.solver_utils as solver_utils

    monkeypatch.setattr(
        solver_utils,
        "get_bridge_weights",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.warns(UserWarning, match="Bridge-weight computation failed"):
        np.testing.assert_allclose(
            compute_bridge_weights([1, 0], np.eye(2)), [1.0, 1.0]
        )

    with pytest.warns(UserWarning, match="Bridge-weight computation failed"):
        out = prepare_trait_inputs(
            species_list_file=str(tmp_path / "species.txt"),
            cov_matrix_file=str(tmp_path / "cov.txt"),
            phenotype_file=str(tmp_path / "pheno.csv"),
            phenotype_column="Pheno",
            busco_column="BUSCO",
            covariate_columns=["GC"],
        )

    assert out["species_list"] == ["A_a", "B_b", "C_c"]
    assert out["busco"].shape == (3,)
    assert out["covariates"].shape == (3, 1)
    assert out["covariate_names"] == ["GC"]
    np.testing.assert_allclose(out["bridge_weights"], np.ones(3))
