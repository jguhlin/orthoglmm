import numpy as np
import pandas as pd
import pytest

from orthoglmm.pipeline_io import (
    align_numeric_column,
    compute_bridge_weights,
    load_busco_vector,
    load_data,
    load_prep_bundle,
    normalize_completeness_vector,
    phenotype_to_binary_or_nan,
    prepare_trait_inputs,
    read_species_list,
    standardize_optional_vector,
    validate_prep_bundle,
)


def test_species_phenotype_and_vector_helpers(tmp_path):
    species_file = tmp_path / "species.txt"
    species_file.write_text("A_a\n", encoding="utf-8")
    assert read_species_list(str(species_file)) == ["A_a"]

    assert phenotype_to_binary_or_nan("yes") == 1
    assert phenotype_to_binary_or_nan("TRUE") == 1
    assert phenotype_to_binary_or_nan("solitary") == 0
    assert np.isnan(phenotype_to_binary_or_nan("unknown"))
    assert np.isnan(phenotype_to_binary_or_nan("not_binary"))

    np.testing.assert_allclose(
        normalize_completeness_vector([95.0, 80.0, np.nan])[:2], [0.95, 0.80]
    )
    standardized, keep = standardize_optional_vector([95.0, 80.0, np.nan])
    assert keep.tolist() == [True, True, False]
    assert np.isclose(np.nanmean(standardized[keep]), 0.0)
    constant, constant_keep = standardize_optional_vector([0.8, 0.8])
    np.testing.assert_allclose(constant, [0.0, 0.0])
    assert constant_keep.tolist() == [True, True]
    none_vec, keep_all = standardize_optional_vector([np.nan, np.nan])
    assert none_vec is None
    assert keep_all.tolist() == [True, True]

    df = pd.DataFrame({"Species": ["B_b", "A_a"], "GC": [0.42, 0.50]})
    np.testing.assert_allclose(
        align_numeric_column(df, ["A_a", "B_b"], "GC"), [0.50, 0.42]
    )


def test_load_busco_vector_aligns_and_normalizes(tmp_path):
    busco_csv = tmp_path / "busco.csv"
    busco_csv.write_text("Species,Complete\nA_a,95\nB_b,80\n", encoding="utf-8")
    species = ["A_a", "B_b", "C_c"]
    assert load_busco_vector("", species) is None
    vec = load_busco_vector(str(busco_csv), species)
    assert np.allclose(vec[:2], [0.95, 0.80])
    assert np.isnan(vec[2])

    all_missing = load_busco_vector(str(busco_csv), ["Missing"], normalize=True)
    assert np.isnan(all_missing[0])

    raw = load_busco_vector(str(busco_csv), ["A_a"], normalize=False)
    np.testing.assert_allclose(raw, [95.0])

    with pytest.raises(ValueError, match="BUSCO file missing required columns"):
        load_busco_vector(str(busco_csv), ["A_a"], value_col="Missing")


def test_prepare_trait_inputs_filters_missing_pheno(tmp_path):
    # species list
    (tmp_path / "species.txt").write_text("A_a\nB_b\nC_c\n", encoding="utf-8")
    # covariance 3x3 identity
    (tmp_path / "cov.txt").write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
    # phenotype CSV with one missing
    (tmp_path / "pheno.csv").write_text(
        "Species,Pheno\nA_a,yes\nB_b,no\nC_c,NA\n", encoding="utf-8"
    )

    out = prepare_trait_inputs(
        species_list_file=str(tmp_path / "species.txt"),
        cov_matrix_file=str(tmp_path / "cov.txt"),
        phenotype_file=str(tmp_path / "pheno.csv"),
        phenotype_column="Pheno",
        drop_missing_phenotypes=True,
    )

    # should drop C_c and keep 2x2 cov
    assert out["phylo_cov"].shape == (2, 2)
    assert out["phenotype"].shape[0] == 2
    assert out["species_list"] == ["A_a", "B_b"]


def test_load_data_covariates_busco_and_error_paths(tmp_path):
    (tmp_path / "species.txt").write_text("A_a\nB_b\nC_c\n", encoding="utf-8")
    (tmp_path / "cov.txt").write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
    (tmp_path / "pheno.csv").write_text(
        "Species,Pheno,BUSCO,GC\nA_a,yes,95,0.40\nB_b,no,,0.55\nC_c,true,80,0.60\n",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match="BUSCO column has missing"):
        species, cov, y, busco, covariates, cov_names = load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
            drop_missing_phenotypes=True,
            busco_column="busco",
            covariate_columns=[" gc "],
            return_busco=True,
        )

    assert species == ["A_a", "C_c"]
    assert cov.shape == (2, 2)
    np.testing.assert_array_equal(y, [1, 1])
    assert busco.shape == (2,)
    assert covariates.shape == (2, 1)
    assert cov_names == ["GC"]

    with pytest.raises(ValueError, match="Phenotype column"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno.csv"),
            "missing",
        )
    with pytest.raises(ValueError, match="Covariate column"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
            covariate_columns=["missing"],
        )

    with pytest.raises(ValueError, match="BUSCO column"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
            busco_column="missing",
        )

    (tmp_path / "pheno_all_missing_busco.csv").write_text(
        "Species,Pheno,BUSCO\nA_a,yes,\nB_b,no,\nC_c,true,\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="BUSCO adjustment will be disabled"):
        species, cov, y, busco, _, _ = load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno_all_missing_busco.csv"),
            "Pheno",
            busco_column="BUSCO",
            return_busco=True,
        )
    assert species == ["A_a", "B_b", "C_c"]
    assert busco is None


def test_load_data_validation_and_warning_paths(tmp_path):
    (tmp_path / "species.txt").write_text("A_a\nB_b\n", encoding="utf-8")
    (tmp_path / "pheno.csv").write_text(
        "Species,Pheno,GC\nA_a,yes,0.40\nB_b,no,0.55\n",
        encoding="utf-8",
    )

    (tmp_path / "bad_dim_cov.txt").write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Mismatch between species list"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "bad_dim_cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
        )

    (tmp_path / "nan_cov.txt").write_text("1 nan\n0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="covariance matrix"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "nan_cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
        )

    (tmp_path / "singular_cov.txt").write_text("1 1\n1 1\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="not positive definite"):
        species, cov, y = load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "singular_cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
        )
    assert species == ["A_a", "B_b"]
    assert cov.shape == (2, 2)
    np.testing.assert_array_equal(y, [1, 0])

    (tmp_path / "missing_pheno.csv").write_text(
        "Species,Pheno\nA_a,unknown\nB_b,NA\n", encoding="utf-8"
    )
    (tmp_path / "cov.txt").write_text("1 0\n0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No species with non-missing phenotype"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "missing_pheno.csv"),
            "Pheno",
        )


def test_load_data_busco_file_and_no_drop_paths(tmp_path, monkeypatch):
    (tmp_path / "species.txt").write_text("A_a\nB_b\n", encoding="utf-8")
    (tmp_path / "cov.txt").write_text("1 0\n0 1\n", encoding="utf-8")
    (tmp_path / "pheno.csv").write_text(
        "Species,Pheno\nA_a,yes\nB_b,no\n", encoding="utf-8"
    )
    (tmp_path / "busco.csv").write_text(
        "Species,Complete\nA_a,95\nB_b,80\n", encoding="utf-8"
    )

    species, cov, y, busco, covariates, cov_names = load_data(
        str(tmp_path / "species.txt"),
        str(tmp_path / "cov.txt"),
        str(tmp_path / "pheno.csv"),
        "Pheno",
        drop_missing_phenotypes=False,
        busco_file=str(tmp_path / "busco.csv"),
        return_busco=True,
    )
    assert species == ["A_a", "B_b"]
    assert cov.shape == (2, 2)
    np.testing.assert_array_equal(y, [1, 0])
    np.testing.assert_allclose(busco, [1.0, -1.0])
    assert covariates is None
    assert cov_names == []

    original_eigvalsh = np.linalg.eigvalsh

    def raise_linalg_error(_matrix):
        raise np.linalg.LinAlgError("no eigvals")

    monkeypatch.setattr(np.linalg, "eigvalsh", raise_linalg_error)
    with pytest.warns(UserWarning, match="Could not compute eigenvalues"):
        load_data(
            str(tmp_path / "species.txt"),
            str(tmp_path / "cov.txt"),
            str(tmp_path / "pheno.csv"),
            "Pheno",
        )
    monkeypatch.setattr(np.linalg, "eigvalsh", original_eigvalsh)

    (tmp_path / "pheno_with_missing.csv").write_text(
        "Species,Pheno\nA_a,yes\nB_b,unknown\n", encoding="utf-8"
    )
    species, cov, y, busco, _, _ = load_data(
        str(tmp_path / "species.txt"),
        str(tmp_path / "cov.txt"),
        str(tmp_path / "pheno_with_missing.csv"),
        "Pheno",
        drop_missing_phenotypes=True,
        busco_file=str(tmp_path / "busco.csv"),
        return_busco=True,
    )
    assert species == ["A_a"]
    assert cov.shape == (1, 1)
    np.testing.assert_array_equal(y, [1])
    np.testing.assert_allclose(busco, [0.0])

    (tmp_path / "pheno_missing_covariate.csv").write_text(
        "Species,Pheno,GC\nA_a,yes,0.42\nB_b,unknown,0.57\n", encoding="utf-8"
    )
    species, cov, y, busco, covariates, cov_names = load_data(
        str(tmp_path / "species.txt"),
        str(tmp_path / "cov.txt"),
        str(tmp_path / "pheno_missing_covariate.csv"),
        "Pheno",
        drop_missing_phenotypes=True,
        covariate_columns=["GC"],
        return_busco=True,
    )
    assert species == ["A_a"]
    assert cov.shape == (1, 1)
    np.testing.assert_array_equal(y, [1])
    assert busco is None
    np.testing.assert_allclose(covariates, [[0.42]])
    assert cov_names == ["GC"]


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
