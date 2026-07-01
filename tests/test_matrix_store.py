from pathlib import Path

import numpy as np
import pytest

from orthoglmm.matrix_store import (
    MatrixStore,
    build_matrix_cache,
    count_text_matrix_rows,
    iter_text_matrix_rows,
)


def test_iter_text_matrix_rows_filters_bounds_and_metadata(
    tmp_path: Path, write_small_matrix, write_small_metadata
):
    matrix_path = tmp_path / "matrix.tsv"
    metadata_path = tmp_path / "metadata.tsv"
    write_small_matrix(matrix_path)
    write_small_metadata(metadata_path)

    rows = list(
        iter_text_matrix_rows(
            matrix_path,
            ["B", "C", "A"],
            metadata_path=metadata_path,
            chunksize=2,
            row_start=1,
            row_end=4,
            row_ids=["OG2", "OG4"],
            default_feature_type="custom_default",
        )
    )

    assert [row.row_id for row in rows] == ["OG2", "OG4"]
    assert [row.row_index for row in rows] == [1, 3]
    np.testing.assert_allclose(rows[0].counts, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(rows[1].counts, [0.0, 0.0, 5.0])
    assert rows[0].metadata["feature_type"] == "duplication_event"
    assert rows[0].metadata["parent_orthogroup_id"] == "P2"
    assert rows[1].metadata["feature_type"] == "xenolog_orthogroup"


def test_matrix_store_reads_text_rows_and_selected_ids(
    tmp_path: Path, write_small_matrix
):
    matrix_path = tmp_path / "matrix.tsv"
    write_small_matrix(matrix_path)

    store = MatrixStore(
        matrix_path=matrix_path,
        species_list=["A", "B", "C"],
        chunksize=2,
        default_feature_type="fallback",
    )

    assert store.n_rows == 4
    assert store.chunk_bounds(1, 3) == (2, 4)
    assert store.get_row("missing") is None

    selected = store.get_rows(["OG3", "OG1"])
    assert set(selected) == {"OG1", "OG3"}
    np.testing.assert_allclose(selected["OG1"].counts, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(selected["OG3"].counts, [3.0, 4.0, 0.0])
    assert selected["OG1"].metadata["feature_type"] == "orthogroup"
    assert selected["OG3"].metadata["parent_orthogroup_id"] == "OG3"


def test_matrix_store_cache_round_trips_dense_and_sparse_layouts(
    tmp_path: Path, write_small_matrix, write_small_metadata
):
    matrix_path = tmp_path / "matrix.tsv"
    metadata_path = tmp_path / "metadata.tsv"
    write_small_matrix(matrix_path)
    write_small_metadata(metadata_path)

    for layout in ["dense", "sparse"]:
        cache_path = tmp_path / f"{layout}_cache"
        manifest = build_matrix_cache(
            matrix_path,
            cache_path,
            ["A", "B"],
            metadata_path=metadata_path,
            chunksize=2,
            matrix_kind="test",
            layout=layout,
        )
        store = MatrixStore(cache_path=cache_path, species_list=["B", "A", "C"])

        assert manifest["layout"] == f"{layout}_parquet"
        assert store.n_rows == 4
        row = store.get_row("OG4")
        assert row is not None
        np.testing.assert_allclose(row.counts, [0.0, 5.0, 0.0])
        assert row.metadata["feature_type"] == "xenolog_orthogroup"
        assert [r.row_id for r in store.iter_rows(row_start=1, row_end=3)] == [
            "OG2",
            "OG3",
        ]


def test_matrix_store_validates_inputs(tmp_path: Path, write_small_matrix):
    empty = tmp_path / "empty.tsv"
    empty.write_text("", encoding="utf-8")
    assert count_text_matrix_rows(empty) == 0

    bad = tmp_path / "bad.tsv"
    bad.write_text("feature_id\tA\nOG1\tinf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NaN or infinite"):
        list(iter_text_matrix_rows(bad, ["A"], chunksize=1))

    with pytest.raises(ValueError, match="requires matrix_path or cache_path"):
        MatrixStore(species_list=["A"])

    matrix_path = tmp_path / "matrix.tsv"
    write_small_matrix(matrix_path)
    with pytest.raises(ValueError, match="matrix cache layout"):
        build_matrix_cache(matrix_path, tmp_path / "cache", ["A"], layout="wide")
