from __future__ import annotations

from argparse import Namespace

import pandas as pd

from orthoglmm.solver_io import (
    StreamingResultWriter,
    find_resume_checkpoint,
    load_resume_rows,
    resolve_checkpoint_path,
    write_checkpoint,
    write_solver_outputs,
)


def test_checkpoint_path_prefers_explicit_path(tmp_path):
    explicit = tmp_path / "chosen.csv"
    args = Namespace(checkpoint_path=str(explicit), out_csv=str(tmp_path / "out.csv"))

    assert resolve_checkpoint_path(args) == explicit


def test_checkpoint_round_trip_and_resume_rows(tmp_path):
    out_csv = tmp_path / "results.csv"
    checkpoint = tmp_path / "checkpoints" / "results.checkpoint.csv"
    args = Namespace(resume=True, out_csv=str(out_csv))
    rows = [
        {"orthogroup_id": "OG1", "beta": 0.1},
        {"orthogroup_id": "OG2", "beta": -0.2},
    ]

    write_checkpoint(rows, checkpoint)
    loaded_rows, done_ogs, row_count = load_resume_rows(args, checkpoint)

    assert row_count == 2
    assert done_ogs == {"OG1", "OG2"}
    assert loaded_rows == rows
    assert find_resume_checkpoint(args, checkpoint) == checkpoint


def test_write_solver_outputs_csv_and_parquet(tmp_path):
    df = pd.DataFrame([{"orthogroup_id": "OG1", "beta": 0.5}])
    out_csv = tmp_path / "stats.csv"

    written = write_solver_outputs(df, out_csv, "both")

    assert written == [str(out_csv), str(out_csv.with_suffix(".parquet"))]
    assert pd.read_csv(out_csv).to_dict(orient="records") == [
        {"orthogroup_id": "OG1", "beta": 0.5}
    ]
    assert pd.read_parquet(out_csv.with_suffix(".parquet")).to_dict(
        orient="records"
    ) == [{"orthogroup_id": "OG1", "beta": 0.5}]


def test_streaming_result_writer_rewrites_csv_header_for_new_columns(tmp_path):
    writer = StreamingResultWriter(tmp_path / "stream.csv", "csv", batch_size=1)

    writer.append([{"orthogroup_id": "OG1", "beta": 0.1}])
    writer.append([{"orthogroup_id": "OG2", "beta": 0.2, "extra": "x"}])
    written = writer.close()

    assert written == [str(tmp_path / "stream.csv")]
    assert pd.read_csv(tmp_path / "stream.csv", keep_default_na=False).to_dict(
        orient="records"
    ) == [
        {"orthogroup_id": "OG1", "beta": 0.1, "extra": ""},
        {"orthogroup_id": "OG2", "beta": 0.2, "extra": "x"},
    ]
