from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orthoglmm.pipeline_io import (
    align_count_matrix_dataframe,
    count_matrix_missing_species,
    load_count_matrix,
    matrix_to_predictors,
    warn_if_many_missing_species,
)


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


def test_count_matrix_alignment_helpers_and_warnings():
    df = pd.DataFrame({"OG": ["OG1", "OG2"], "B_b": [2, 0], "A_a": [1, 3]})

    assert count_matrix_missing_species(["B_b", "A_a"], ["A_a", "C_c"]) == ["C_c"]
    ids, counts = align_count_matrix_dataframe(df, ["A_a", "B_b", "C_c"])
    assert ids == ["OG1", "OG2"]
    np.testing.assert_allclose(counts, [[1.0, 2.0, 0.0], [3.0, 0.0, 0.0]])

    empty_ids, empty_counts = align_count_matrix_dataframe(df, [])
    assert empty_ids == ["OG1", "OG2"]
    assert empty_counts.shape == (2, 0)

    with pytest.warns(UserWarning, match="missing in count matrix"):
        warn_if_many_missing_species(["C_c"], 2)
    warn_if_many_missing_species([], 2)

    with pytest.raises(ValueError, match="at least one ID column"):
        align_count_matrix_dataframe(pd.DataFrame({"OG": ["OG1"]}), ["A_a"])


def test_load_count_matrix_rejects_nonfinite_and_warns_negative(tmp_path: Path):
    bad = tmp_path / "bad.tsv"
    bad.write_text("OG\tA_a\nOG1\tinf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="count matrix"):
        load_count_matrix(str(bad), ["A_a"], sep="\t")

    negative = tmp_path / "negative.tsv"
    negative.write_text("OG\tA_a\nOG1\t-1\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="negative values"):
        ids, counts = load_count_matrix(str(negative), ["A_a"], sep="\t")
    assert ids == ["OG1"]
    np.testing.assert_allclose(counts, [[-1.0]])


def test_matrix_to_predictors_derives_presence_and_counts():
    row = np.array([0.0, 1.0, 5.0, 0.0])
    presence, copynumber = matrix_to_predictors(row)
    np.testing.assert_array_equal(presence, np.array([0, 1, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(copynumber, np.array([0, 1, 5, 0], dtype=np.int32))

    with pytest.raises(ValueError, match="count row"):
        matrix_to_predictors(np.array([1.0, np.nan]))
