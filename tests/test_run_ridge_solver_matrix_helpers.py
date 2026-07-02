from __future__ import annotations

# ruff: noqa: F401
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.run_ridge_solver as ridge_mod
import orthoglmm.solver_runner as solver_runner
from scripts.run_ridge_solver import (
    AsyncProgressLogger,
    _apply_output_dir_defaults,
    build_solver_meta,
    _find_resume_checkpoint,
    _load_resume_rows,
    _maybe_write_checkpoint,
    _resolve_checkpoint_path,
    _solve_count_matrix_rows,
    _solve_for_feature_row,
    _solve_for_predictors,
    _solve_response_pair,
    _solver_covariates_and_weights,
    _solver_pad_target,
    _solver_result_row,
    _use_pc_fallback,
    load_prep_bundle,
    run_count_matrix,
    run_feature_matrix,
    slice_family_chunk,
    solver_input_paths,
    StreamingResultWriter,
    tree_paths_from_args,
    validate_prep_bundle,
    write_checkpoint,
    write_solver_outputs,
    _write_solver_summary,
)
from orthoglmm.feature_matrix import (
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
)
from orthoglmm.matrix_store import MatrixStore, build_matrix_cache
from orthoglmm.solver_io import (
    AsyncProgressLogger as PackageAsyncProgressLogger,
    StreamingResultWriter as PackageStreamingResultWriter,
    find_resume_checkpoint as package_find_resume_checkpoint,
    load_resume_rows as package_load_resume_rows,
    resolve_checkpoint_path as package_resolve_checkpoint_path,
    write_checkpoint as package_write_checkpoint,
    write_solver_outputs as package_write_solver_outputs,
)
from orthoglmm.solver_cli import build_parser as package_build_parser
from orthoglmm.solver_config import (
    build_solver_meta as package_build_solver_meta,
    solver_input_paths as package_solver_input_paths,
    tree_paths_from_args as package_tree_paths_from_args,
)
from orthoglmm.solver_output import solver_result_row
from orthoglmm.solver_runner import (
    EXACT_RESPONSE_RESULT_CACHE as package_exact_response_result_cache,
    exact_response_cache_key as package_exact_response_cache_key,
    solve_for_feature_row as package_solve_for_feature_row,
    solve_for_predictors as package_solve_for_predictors,
    solve_response_pair as package_solve_response_pair,
    solver_covariates_and_weights as package_solver_covariates_and_weights,
    solver_pad_target as package_solver_pad_target,
    use_pc_fallback as package_use_pc_fallback,
)


def test_solve_count_matrix_rows_skips_resume_and_checkpoints(tmp_path: Path):
    args = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        resume=True,
        checkpoint_every=2,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=8,
    )
    checkpoint = _resolve_checkpoint_path(args)
    write_checkpoint(
        [{"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.0}],
        checkpoint,
    )
    seen = []

    def fake_solve(**kwargs):
        seen.append(kwargs)
        assert kwargs["predictor_source"] == "matrix"
        presence, copy_number = kwargs["predictors"]
        return [
            {
                "orthogroup_id": kwargs["orthogroup_id"],
                "test_mode": "presence_absence",
                "presence_sum": int(presence.sum()),
                "copy_sum": int(copy_number.sum()),
            },
            {"orthogroup_id": kwargs["orthogroup_id"], "test_mode": "copy_number"},
        ]

    class Logger:
        def __init__(self):
            self.messages = []

        def put(self, msg):
            self.messages.append(msg)
            return True

    logger = Logger()
    rows = _solve_count_matrix_rows(
        family_ids=["OG1", "OG2", "OG3"],
        counts=np.array([[1, 0, 1], [0, 0, 0], [2, 0, 1]], dtype=float),
        prep={"species_list": ["A", "B", "C"]},
        args=args,
        rho=0.2,
        checkpoint_path=checkpoint,
        solve_func=fake_solve,
        progress_logger=logger,
        clock=iter([0.0, 1.0, 1.5, 2.0, 3.0, 3.2, 4.0]).__next__,
    )

    assert [call["orthogroup_id"] for call in seen] == ["OG2", "OG3"]
    assert [row["orthogroup_id"] for row in rows] == ["OG1", "OG2", "OG2", "OG3", "OG3"]
    assert logger.messages[0].startswith("[solver] OG 2/3 OG2")
    assert any("checkpoint ->" in msg for msg in logger.messages)
    ckpt = pd.read_csv(checkpoint)
    assert ckpt["orthogroup_id"].tolist() == ["OG1", "OG2", "OG2", "OG3", "OG3"]


def test_run_count_matrix_chunks_and_injects_solver(tmp_path: Path, capsys):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "OG2\t0\t2\t0\n" "OG3\t1\t1\t1\n",
        encoding="utf-8",
    )
    args = Namespace(
        count_matrix=str(count_matrix),
        count_matrix_sep="\t",
        chunk_index=1,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    calls = []

    def fake_solve(**kwargs):
        calls.append(kwargs["orthogroup_id"])
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    class Logger:
        def put(self, _msg):
            return True

    rows, n_families = run_count_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        solve_func=fake_solve,
        progress_logger=Logger(),
    )

    assert n_families == 3
    assert calls == ["OG3"]
    assert rows == [{"orthogroup_id": "OG3"}]
    assert "Chunk 1/2: OGs 2-2 (1 total)" in capsys.readouterr().out


def test_solver_output_dir_defaults_and_summary(tmp_path: Path):
    args = Namespace(
        output_dir=str(tmp_path / "output"),
        out_csv="genome_wide_stats.csv",
        out_meta="solver_meta.json",
        out_summary=None,
        count_matrix="counts.tsv",
        feature_matrix=None,
        orthofinder_results=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        chunk_index=1,
        n_chunks=3,
        solver_backend="reverse_score",
        ridge_lambda=0.05,
        neff_threshold=15.0,
        auto_rho=True,
    )

    _apply_output_dir_defaults(args)

    assert args.out_csv == str(tmp_path / "output" / "genome_wide_stats.csv")
    assert args.out_meta == str(tmp_path / "output" / "solver_meta.json")
    assert args.out_summary == str(tmp_path / "output" / "solver_summary.json")

    stats = Path(args.out_csv)
    stats.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "orthogroup_id": "OG1",
                "test_mode": "presence_absence",
                "solver_backend": "reverse_score",
                "z_score": 2.0,
                "p_value": 0.01,
            },
            {
                "orthogroup_id": "OG1",
                "test_mode": "copy_number",
                "solver_backend": "reverse_score",
                "z_score": -1.0,
                "p_value": 0.2,
            },
        ]
    ).to_csv(stats, index=False)
    meta = {
        "rho_blend": 0.4,
        "input_window": {
            "label": "OGs",
            "start": 10,
            "end": 20,
            "count": 10,
            "total": 30,
        },
    }

    summary_path = _write_solver_summary(
        args=args,
        written=[str(stats)],
        n_output_rows=2,
        meta=meta,
        runtime={
            "elapsed_seconds": 1.25,
            "pid": 123,
            "max_rss_mb": 42.0,
            "user_cpu_seconds": 0.5,
            "system_cpu_seconds": 0.25,
        },
    )
    payload = json.loads(summary_path.read_text())

    assert payload["input"]["features_total"] == 30
    assert payload["input"]["features_assigned_to_chunk"] == 10
    assert payload["input"]["chunk_index"] == 1
    assert payload["results"]["row_count"] == 2
    assert payload["results"]["feature_count"] == 1
    assert payload["results"]["test_mode_counts"] == {
        "presence_absence": 1,
        "copy_number": 1,
    }
    assert payload["runtime"]["elapsed_seconds"] == 1.25
    assert payload["runtime"]["max_rss_mb"] == 42.0


def test_run_count_matrix_uses_parquet_matrix_cache(tmp_path: Path, capsys):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "OG2\t0\t2\t0\n" "OG3\t1\t1\t1\n",
        encoding="utf-8",
    )
    args = Namespace(
        count_matrix=str(count_matrix),
        count_matrix_sep="\t",
        matrix_cache=str(tmp_path / "counts.cache"),
        build_matrix_cache=True,
        matrix_read_batch_size=1,
        chunk_index=0,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
        solver_backend="auto",
        max_pql_dim=512,
    )
    calls = []

    def fake_solve(**kwargs):
        calls.append((kwargs["orthogroup_id"], kwargs["predictors"][1].tolist()))
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    rows, n_families = run_count_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        solve_func=fake_solve,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert n_families == 3
    assert calls == [("OG1", [1, 0, 1]), ("OG2", [0, 2, 0])]
    assert rows == [{"orthogroup_id": "OG1"}, {"orthogroup_id": "OG2"}]
    assert (tmp_path / "counts.cache" / "manifest.json").exists()
    assert args._matrix_store_mode == "cache"
    assert "Chunk 0/2: OGs 0-1 (2 total)" in capsys.readouterr().out


def test_matrix_store_cache_get_rows_aligns_requested_species(tmp_path: Path):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\nOG1\t1\t2\nOG2\t3\t4\n", encoding="utf-8"
    )
    cache = tmp_path / "counts.cache"
    build_matrix_cache(
        count_matrix,
        cache,
        ["A", "B"],
        chunksize=1,
        matrix_kind="count",
    )

    store = MatrixStore(cache_path=cache, species_list=["B", "C", "A"])
    rows = store.get_rows(["OG2", "missing", "OG1"])

    assert sorted(rows) == ["OG1", "OG2"]
    assert rows["OG1"].counts.tolist() == [2.0, 0.0, 1.0]
    assert rows["OG2"].row_index == 1
    assert (cache / "index.parquet").exists()


def test_matrix_store_sparse_cache_matches_dense_rows(tmp_path: Path):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t2\n" "OG2\t0\t0\t0\n" "OG3\t3\t4\t0\n",
        encoding="utf-8",
    )
    dense = tmp_path / "dense.cache"
    sparse = tmp_path / "sparse.cache"
    build_matrix_cache(count_matrix, dense, ["A", "B", "C"], chunksize=2)
    build_matrix_cache(
        count_matrix, sparse, ["A", "B", "C"], chunksize=2, layout="sparse"
    )

    dense_rows = list(
        MatrixStore(cache_path=dense, species_list=["C", "A"]).iter_rows()
    )
    sparse_rows = list(
        MatrixStore(cache_path=sparse, species_list=["C", "A"]).iter_rows()
    )

    assert [row.row_id for row in sparse_rows] == [row.row_id for row in dense_rows]
    assert [row.row_index for row in sparse_rows] == [
        row.row_index for row in dense_rows
    ]
    assert [row.counts.tolist() for row in sparse_rows] == [
        row.counts.tolist() for row in dense_rows
    ]
    selected = MatrixStore(
        cache_path=sparse, species_list=["B", "missing", "A"]
    ).get_row("OG3")
    assert selected is not None
    assert selected.counts.tolist() == [4.0, 0.0, 3.0]


def test_streaming_result_writer_matches_dataframe_outputs(tmp_path: Path):
    assert StreamingResultWriter is PackageStreamingResultWriter

    rows1 = [{"orthogroup_id": "OG1", "z_score": 1.0}]
    rows2 = [{"orthogroup_id": "OG2", "z_score": 2.0, "feature_type": "orthogroup"}]
    out_csv = tmp_path / "stats.csv"
    writer = StreamingResultWriter(out_csv, "both", batch_size=1)
    writer.append(rows1)
    writer.append(rows2)
    written = writer.close()

    assert written == [str(out_csv), str(out_csv.with_suffix(".parquet"))]
    csv_df = pd.read_csv(out_csv)
    pq_df = pd.read_parquet(out_csv.with_suffix(".parquet"))
    assert csv_df["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert pq_df["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert "feature_type" in csv_df.columns


def test_streaming_feature_rows_match_eager_alignment_and_chunking(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tC\tA\n" "OG1\t3\t1\n" "DUP1\t0\t2\n" "META1\t4\t0\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "META1\tmeta_family_copy_burden\tMETA_PARENT\n",
        encoding="utf-8",
    )
    species = ["A", "B", "C"]

    eager_ids, eager_counts, eager_meta = load_feature_bundle(
        matrix, species, metadata_path=metadata, sep="\t"
    )
    rows = list(
        iter_feature_matrix_rows(
            matrix,
            species,
            metadata_path=metadata,
            sep="\t",
            chunksize=1,
        )
    )

    assert count_feature_matrix_rows(matrix) == 3
    assert [row.feature_id for row in rows] == eager_ids
    np.testing.assert_array_equal(np.vstack([row.counts for row in rows]), eager_counts)
    assert rows[0].counts.tolist() == [1.0, 0.0, 3.0]
    assert rows[0].metadata["feature_type"] == "orthogroup"
    assert rows[1].metadata == eager_meta["DUP1"]

    counts = np.arange(9).reshape(3, 3)
    for chunk_index in range(5):
        _ids, _chunk, start, end = slice_family_chunk(eager_ids, counts, chunk_index, 2)
        assert feature_chunk_bounds(len(eager_ids), chunk_index, 2) == (start, end)

    chunk_rows = list(
        iter_feature_matrix_rows(
            matrix,
            species,
            metadata_path=metadata,
            sep="\t",
            chunksize=2,
            row_start=2,
            row_end=3,
        )
    )
    assert [row.feature_id for row in chunk_rows] == ["META1"]
    assert chunk_rows[0].metadata["feature_type"] == "meta_family_copy_burden"


def test_run_feature_matrix_streams_chunk_and_preserves_dynamic_modes(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "DUP1\t2\t0\t0\n" "XENO1\t0\t1\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "XENO1\txenolog_orthogroup\tOG2\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        orthofinder_results=None,
        chunk_index=1,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    seen = []

    def fake_solve_for_feature_row(**kwargs):
        seen.append(
            (
                kwargs["feature_id"],
                kwargs["counts_row"].tolist(),
                kwargs["feature_metadata"].get("feature_type"),
            )
        )
        return [
            {
                "orthogroup_id": kwargs["feature_id"],
                "test_mode": mode,
            }
            for mode, _response, _family in rrs.mode_specs_for_feature(
                kwargs["counts_row"], kwargs["feature_metadata"].get("feature_type")
            )
        ]

    monkeypatch.setattr(rrs, "_solve_for_feature_row", fake_solve_for_feature_row)

    rows, n_features, generated = run_feature_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert n_features == 3
    assert generated == {}
    assert args._feature_matrix_load_mode == "stream"
    assert seen == [
        ("XENO1", [0.0, 1.0, 1.0], "xenolog_orthogroup"),
    ]
    assert [row["test_mode"] for row in rows] == ["xenolog_presence", "xenolog_count"]
    assert "Chunk 1/2: features 2-2 (1 total)" in capsys.readouterr().out


def test_feature_matrix_stream_resume_skips_completed_without_solving(
    tmp_path: Path, monkeypatch
):
    import scripts.run_ridge_solver as rrs

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\nOG1\t1\t0\nOG2\t0\t2\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=None,
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        orthofinder_results=None,
        chunk_index=0,
        n_chunks=1,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=1,
        resume=True,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    checkpoint = _resolve_checkpoint_path(args)
    write_checkpoint(
        [{"orthogroup_id": "OG1", "test_mode": "presence_absence"}], checkpoint
    )
    seen = []

    def fake_solve_for_feature_row(**kwargs):
        seen.append(kwargs["feature_id"])
        return [{"orthogroup_id": kwargs["feature_id"], "test_mode": "copy_number"}]

    monkeypatch.setattr(rrs, "_solve_for_feature_row", fake_solve_for_feature_row)

    rows, _n_features, _generated = run_feature_matrix(
        args,
        {"species_list": ["A", "B"]},
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )

    assert seen == ["OG2"]
    assert [row["orthogroup_id"] for row in rows] == ["OG1", "OG2"]
