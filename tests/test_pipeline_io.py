import numpy as np

from orthoglmm.pipeline_io import load_busco_vector, prepare_trait_inputs


def test_load_busco_vector_aligns_and_normalizes(tmp_path):
    busco_csv = tmp_path / "busco.csv"
    busco_csv.write_text("Species,Complete\nA_a,95\nB_b,80\n", encoding="utf-8")
    species = ["A_a", "B_b", "C_c"]
    vec = load_busco_vector(str(busco_csv), species)
    assert np.allclose(vec[:2], [0.95, 0.80])
    assert np.isnan(vec[2])


def test_prepare_trait_inputs_filters_missing_pheno(tmp_path):
    # species list
    (tmp_path / "species.txt").write_text("A_a\nB_b\nC_c\n", encoding="utf-8")
    # covariance 3x3 identity
    (tmp_path / "cov.txt").write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")
    # phenotype CSV with one missing
    (tmp_path / "pheno.csv").write_text("Species,Pheno\nA_a,yes\nB_b,no\nC_c,NA\n", encoding="utf-8")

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
