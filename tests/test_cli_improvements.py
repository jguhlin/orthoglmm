from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from orthoglmm import tools
from orthoglmm.merge_parquet import MergeParquetRequest, merge_parquet
from orthoglmm.smoke import _validate_outputs


def test_top_level_help_highlights_common_workflows(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exc:
        tools.main(["--help"])

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "Common workflows:" in out
    assert "orthoglmm smoke" in out
    assert "orthoglmm pipeline --write-config-template run.toml" in out


def test_smoke_command_dispatches_runner(monkeypatch, tmp_path: Path):
    calls = []

    def fake_run_smoke(args: argparse.Namespace) -> Path:
        calls.append(args)
        return Path(args.output_dir)

    monkeypatch.setattr("orthoglmm.smoke.run_smoke", fake_run_smoke)

    tools.main(["smoke", "--output-dir", str(tmp_path), "--overwrite"])

    assert len(calls) == 1
    assert calls[0].output_dir == str(tmp_path)
    assert calls[0].overwrite is True


def test_tools_merge_parquet_subcommand(tmp_path: Path):
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    out = tmp_path / "merged.parquet"
    pd.DataFrame({"x": [1, 2]}).to_parquet(first, index=False)
    pd.DataFrame({"x": [3]}).to_parquet(second, index=False)

    tools.main(
        [
            "merge-parquet",
            str(first),
            str(second),
            "--output",
            str(out),
            "--source-column",
            "shard",
        ]
    )

    merged = pd.read_parquet(out)
    assert merged["x"].tolist() == [1, 2, 3]
    assert merged["shard"].str.endswith(".parquet").all()


def test_package_merge_parquet_rejects_output_as_input(tmp_path: Path):
    shard = tmp_path / "shard.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(shard, index=False)

    with pytest.raises(SystemExit, match="Output path must not be one of the input"):
        merge_parquet(
            MergeParquetRequest(
                inputs=[shard],
                output=shard,
                source_column=None,
                compression="snappy",
                overwrite=False,
            )
        )


def test_smoke_output_validation_requires_calibrated_columns(tmp_path: Path):
    (tmp_path / "solver").mkdir()
    (tmp_path / "null_chunks").mkdir()
    for rel in [
        "prep.npz",
        "solver/genome_wide_stats.csv",
        "solver/genome_wide_stats.parquet",
        "solver/solver_meta.json",
        "null_chunks/chunk0.parquet",
        "null_chunks/chunk1.parquet",
        "calibrated_top_candidates.csv",
        "calibrated_calibrator.json",
        "calibrated_summary.json",
    ]:
        (tmp_path / rel).write_text("placeholder", encoding="utf-8")
    (tmp_path / "solver/solver_summary.json").write_text(
        json.dumps({"results": {"row_count": 1}}), encoding="utf-8"
    )
    pd.DataFrame({"empirical_p": [1.0]}).to_csv(
        tmp_path / "calibrated_genome_wide_stats.csv", index=False
    )

    with pytest.raises(SystemExit, match="missing columns"):
        _validate_outputs(tmp_path)
