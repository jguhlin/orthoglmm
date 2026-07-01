import numpy as np
import pandas as pd
import pytest

from orthoglmm.pipeline_io import (
    align_numeric_column,
    load_busco_vector,
    normalize_completeness_vector,
    phenotype_to_binary_or_nan,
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
