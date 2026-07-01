from types import SimpleNamespace

import pandas as pd
import pytest

from orthoglmm.calibrate_io import (
    file_sha256,
    parse_solver_null_chunk_indices,
    read_solver_null_fit_metadata,
    resolve_solver_null_chunk_indices,
    solver_null_chunk_task_count,
    solver_null_output_path,
    task_belongs_to_solver_null_chunk,
    validate_completed_solver_null_chunk,
    validate_solver_null_shard,
    write_json_atomic,
    write_solver_null_fit_metadata,
    write_solver_null_rows,
)


def _null_row(settings_hash: str = "hash1", compatibility_hash: str = "compat") -> dict:
    return {
        "mode": "presence_absence",
        "bin_id": "global",
        "orthogroup_id": "OG1",
        "perm_index": 0,
        "task_index": 0,
        "z": 0.5,
        "settings_hash": settings_hash,
        "compatibility_hash": compatibility_hash,
        "signature_id": "sig1",
        "signature_member_count": 1,
    }


def test_solver_null_chunk_parsing_and_output_paths(tmp_path):
    assert parse_solver_null_chunk_indices("0,2-4,2") == [0, 2, 3, 4]
    for spec in ["", "x", "2-1", "1,,2", "-1"]:
        with pytest.raises(ValueError):
            parse_solver_null_chunk_indices(spec)

    args = SimpleNamespace(
        solver_null_n_chunks=5,
        solver_null_chunk_indices="1,3",
        solver_null_chunk_index=0,
        solver_null_output_dir=str(tmp_path / "chunks"),
        solver_null_output=None,
        out_prefix=str(tmp_path / "cal"),
    )
    assert resolve_solver_null_chunk_indices(args) == [1, 3]
    assert solver_null_chunk_task_count(10, 3, 1) == 3
    assert task_belongs_to_solver_null_chunk(7, 3, 1)
    assert solver_null_output_path(args, 3) == tmp_path / "chunks" / "chunk3.parquet"

    args.solver_null_chunk_indices = None
    args.solver_null_output_dir = None
    args.solver_null_output = None
    assert resolve_solver_null_chunk_indices(args) == [0]
    assert solver_null_output_path(args, 0) == tmp_path / "cal_null_chunk0.parquet"


def test_solver_null_row_and_metadata_round_trip_csv(tmp_path):
    output = tmp_path / "chunk0.csv"
    rows = [_null_row()]

    out_df = write_solver_null_rows(rows, output, atomic=True)
    metadata = {
        "settings_hash": "hash1",
        "chunk_index": 0,
        "n_chunks": 1,
        "output_hash_sha256": file_sha256(output),
    }
    meta_path = write_solver_null_fit_metadata(output, metadata, atomic=True)

    assert output.exists()
    assert meta_path == output.with_suffix(".csv.json")
    assert read_solver_null_fit_metadata(output) == metadata
    assert out_df["mode"].tolist() == ["presence_absence"]
    assert validate_completed_solver_null_chunk(
        output=output,
        state={"settings_hash": "hash1"},
        n_chunks=1,
        chunk_index=0,
    )

    payload_path = tmp_path / "nested" / "payload.json"
    write_json_atomic(payload_path, {"ok": True})
    assert payload_path.read_text().strip().startswith("{")


def test_solver_null_atomic_write_removes_failed_temp_file(tmp_path, monkeypatch):
    output = tmp_path / "chunk0.csv"
    original_to_csv = pd.DataFrame.to_csv

    def fail_after_csv_write(self, path, *args, **kwargs):
        original_to_csv(self, path, *args, **kwargs)
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_after_csv_write)
    with pytest.raises(RuntimeError, match="synthetic write failure"):
        write_solver_null_rows([_null_row()], output, atomic=True)

    assert not output.exists()
    assert list(tmp_path.glob(".chunk0.csv.*.tmp")) == []


def test_validate_solver_null_shard_accepts_compatibility_hash(tmp_path):
    shard = pd.DataFrame(
        [_null_row(settings_hash="stale", compatibility_hash="compat")]
    )

    validate_solver_null_shard(
        shard,
        tmp_path / "chunk.csv",
        expected_hash="hash1",
        expected_compatibility_hash={"compat"},
    )

    with pytest.raises(ValueError, match="required columns"):
        validate_solver_null_shard(
            pd.DataFrame({"mode": ["presence_absence"]}),
            tmp_path / "bad.csv",
            expected_hash="hash1",
        )
    with pytest.raises(ValueError, match="settings hash mismatch"):
        validate_solver_null_shard(
            shard,
            tmp_path / "chunk.csv",
            expected_hash="hash1",
            expected_compatibility_hash="other",
        )


def test_validate_completed_solver_null_chunk_rejects_bad_sidecars(tmp_path):
    output = tmp_path / "chunk0.csv"
    rows = [_null_row()]
    write_solver_null_rows(rows, output, atomic=True)

    assert not validate_completed_solver_null_chunk(
        output=output,
        state={"settings_hash": "hash1"},
        n_chunks=1,
        chunk_index=0,
    )

    metadata = {
        "settings_hash": "hash1",
        "chunk_index": 1,
        "n_chunks": 1,
        "output_hash_sha256": file_sha256(output),
    }
    write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="wrong chunk index"):
        validate_completed_solver_null_chunk(
            output=output,
            state={"settings_hash": "hash1"},
            n_chunks=1,
            chunk_index=0,
        )

    metadata["chunk_index"] = 0
    metadata["output_hash_sha256"] = "bad"
    write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="output hash mismatch"):
        validate_completed_solver_null_chunk(
            output=output,
            state={"settings_hash": "hash1"},
            n_chunks=1,
            chunk_index=0,
        )
