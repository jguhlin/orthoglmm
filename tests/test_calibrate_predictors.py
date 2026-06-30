from __future__ import annotations

from argparse import Namespace

import numpy as np

from orthoglmm.calibrate_predictors import (
    iter_predictor_batches,
    load_predictor_map,
    stream_feature_solver_metadata,
)


def _write_feature_inputs(tmp_path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n"
        "DUP1\t1\t0\t2\n"
        "XENO1\t0\t1\t1\n"
        "META1\t2\t2\t0\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "XENO1\txenolog_orthogroup\tOG2\n"
        "META1\tmeta_family_copy_burden\tMF1\n",
        encoding="utf-8",
    )
    return matrix, metadata


def _args(matrix, metadata, **overrides):
    values = {
        "count_matrix": None,
        "count_matrix_sep": None,
        "feature_matrix": str(matrix),
        "feature_metadata": str(metadata),
        "feature_matrix_read_chunksize": 1,
        "feature_matrix_sep": "\t",
        "gene_tree_glob": None,
        "gene_tree_list": None,
        "matrix_cache": None,
        "matrix_read_batch_size": 1,
        "solver_meta": None,
    }
    values.update(overrides)
    return Namespace(**values)


def test_load_predictor_map_streams_requested_feature_subset(tmp_path):
    matrix, metadata = _write_feature_inputs(tmp_path)
    args = _args(matrix, metadata)

    predictor_map = load_predictor_map(args, ["A", "B", "C"], {"XENO1"})

    assert set(predictor_map) == {"XENO1"}
    np.testing.assert_array_equal(predictor_map["XENO1"], np.array([0.0, 1.0, 1.0]))
    assert args._feature_metadata_by_id["XENO1"]["feature_type"] == "xenolog_orthogroup"


def test_stream_feature_solver_metadata_matches_loaded_feature_modes(tmp_path):
    matrix, metadata = _write_feature_inputs(tmp_path)
    args = _args(matrix, metadata)

    predictor_map = load_predictor_map(args, ["A", "B", "C"])
    mode_meta, bin_payload, global_meta = stream_feature_solver_metadata(
        args,
        ["A", "B", "C"],
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
    )

    assert set(mode_meta) == {
        "duplication_presence",
        "duplication_count",
        "xenolog_presence",
        "xenolog_count",
        "meta_family_copy_burden",
    }
    assert bin_payload["duplication_presence"]["type"] == "fixed_prevalence"
    assert bin_payload["xenolog_count"]["type"] == "quantile_mean_count_x_zero_fraction"
    assert {row["og_id"] for row in global_meta} == set(predictor_map)


def test_iter_predictor_batches_preserves_requested_ids_and_metadata(tmp_path):
    matrix, metadata = _write_feature_inputs(tmp_path)
    args = _args(matrix, metadata)

    batches = list(
        iter_predictor_batches(
            args,
            ["A", "B", "C"],
            {"DUP1", "META1"},
            batch_size=1,
        )
    )

    assert [row_id for batch in batches for row_id, _predictor in batch] == [
        "DUP1",
        "META1",
    ]
    assert args._feature_metadata_by_id["META1"]["feature_type"] == (
        "meta_family_copy_burden"
    )
