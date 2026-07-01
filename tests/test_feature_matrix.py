from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orthoglmm.feature_matrix import (
    bundle_from_count_dataframe,
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
    load_feature_metadata_subset,
    mode_family,
    mode_response_from_counts,
    mode_specs_for_feature,
    write_feature_bundle,
)


def test_iter_feature_matrix_rows_filters_bounds_and_metadata(
    tmp_path: Path, write_small_matrix, write_small_metadata
):
    matrix_path = tmp_path / "features.tsv"
    metadata_path = tmp_path / "metadata.tsv"
    write_small_matrix(matrix_path)
    write_small_metadata(metadata_path, {"OG4": "meta_family_copy_burden"})

    rows = list(
        iter_feature_matrix_rows(
            matrix_path,
            ["B", "C", "A"],
            metadata_path=metadata_path,
            chunksize=2,
            row_start=1,
            row_end=4,
            feature_ids=["OG2", "OG4"],
        )
    )

    assert [row.feature_id for row in rows] == ["OG2", "OG4"]
    assert [row.row_index for row in rows] == [1, 3]
    np.testing.assert_allclose(rows[0].counts, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(rows[1].counts, [0.0, 0.0, 5.0])
    assert rows[0].metadata["feature_type"] == "duplication_event"
    assert rows[0].metadata["parent_orthogroup_id"] == "P2"
    assert rows[1].metadata["feature_type"] == "meta_family_copy_burden"


def test_feature_bundle_round_trips_with_normalized_metadata(tmp_path: Path):
    df = pd.DataFrame({"feature": ["OG1", "OG2"], "B": [2, 0], "A": [1, 3]})
    metadata = pd.DataFrame(
        {
            "id": ["OG2"],
            "feature_type": ["xenolog_orthogroup"],
            "parent_orthogroup_id": ["PX"],
        }
    )
    bundle = bundle_from_count_dataframe(df, ["A", "B", "C"], metadata=metadata)
    paths = write_feature_bundle(bundle, tmp_path, prefix="scan")

    feature_ids, counts, meta = load_feature_bundle(
        paths["feature_matrix"],
        ["C", "A", "B"],
        metadata_path=paths["feature_metadata"],
    )

    assert feature_ids == ["OG1", "OG2"]
    np.testing.assert_allclose(counts, [[0.0, 1.0, 2.0], [0.0, 3.0, 0.0]])
    assert meta["OG1"]["feature_type"] == "orthogroup"
    assert meta["OG1"]["parent_orthogroup_id"] == "OG1"
    assert meta["OG2"]["feature_type"] == "xenolog_orthogroup"
    assert meta["OG2"]["parent_orthogroup_id"] == "PX"


def test_feature_metadata_subset_preserves_requested_order_and_defaults(
    tmp_path: Path, write_small_metadata
):
    metadata_path = tmp_path / "metadata.tsv"
    write_small_metadata(metadata_path, {"OG4": "meta_family_copy_burden"})

    subset = load_feature_metadata_subset(
        metadata_path, ["OG4", "missing", "OG1"], chunksize=1
    )

    assert list(subset) == ["OG4", "missing", "OG1"]
    assert subset["OG4"]["feature_type"] == "meta_family_copy_burden"
    assert subset["missing"]["feature_type"] == "orthogroup"
    assert subset["missing"]["parent_orthogroup_id"] == "missing"


def test_feature_matrix_helpers_validate_bounds_modes_and_counts(
    tmp_path: Path, write_small_matrix
):
    matrix_path = tmp_path / "features.tsv"
    write_small_matrix(matrix_path)

    assert count_feature_matrix_rows(matrix_path) == 4
    assert feature_chunk_bounds(10, 2, 3) == (8, 10)
    assert [
        (name, family)
        for name, _response, family in mode_specs_for_feature(
            np.array([0, 2, 3]), "duplication_event"
        )
    ] == [("duplication_presence", "bernoulli"), ("duplication_count", "poisson")]
    assert mode_family("meta_family_diversity") == "poisson"
    np.testing.assert_array_equal(
        mode_response_from_counts("presence_absence", np.array([0, 2, 0])),
        np.array([0.0, 1.0, 0.0]),
    )

    bad = tmp_path / "bad.tsv"
    bad.write_text("feature_id\tA\nOG1\t-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="negative"):
        list(iter_feature_matrix_rows(bad, ["A"], chunksize=1))

    with pytest.raises(ValueError, match="Unsupported test mode"):
        mode_family("not_a_mode")
