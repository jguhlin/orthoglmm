import numpy as np
import pandas as pd
import pytest

from orthoglmm.pipeline_io import (
    align_numeric_column,
    load_busco_vector,
    load_data,
    normalize_completeness_vector,
    phenotype_to_binary_or_nan,
    prepare_trait_inputs,
    read_species_list,
    standardize_optional_vector,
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
    vec = load_busco_vector(str(busco_csv), species)
    assert np.allclose(vec[:2], [0.95, 0.80])
    assert np.isnan(vec[2])

    all_missing = load_busco_vector(str(busco_csv), ["Missing"], normalize=True)
    assert np.isnan(all_missing[0])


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
