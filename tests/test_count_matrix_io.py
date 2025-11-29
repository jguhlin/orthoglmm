from pathlib import Path

import numpy as np

from orthoglmm.pipeline_io import load_count_matrix, matrix_to_predictors


def test_load_count_matrix_aligns_species_and_fills_missing(tmp_path: Path):
    # species_list has three species; the matrix only carries two of them.
    species_list = ["A_a", "B_b", "C_c"]
    txt = "OG\tA_a\tB_b\nOG1\t1\t0\nOG2\t2\t3\n"
    path = tmp_path / "counts.tsv"
    path.write_text(txt, encoding="utf-8")

    ids, counts = load_count_matrix(str(path), species_list, sep="\t")

    assert ids == ["OG1", "OG2"]
    assert counts.shape == (2, 3)
    # Last species (C_c) missing in table -> zeros
    expected = np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0]])
    np.testing.assert_allclose(counts, expected)


def test_matrix_to_predictors_derives_presence_and_counts():
    row = np.array([0.0, 1.0, 5.0, 0.0])
    presence, copynumber = matrix_to_predictors(row)
    np.testing.assert_array_equal(presence, np.array([0, 1, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(copynumber, np.array([0, 1, 5, 0], dtype=np.int32))

