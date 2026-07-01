from pathlib import Path

import pandas as pd
import pytest

from scripts.merge_parquet import (
    MergeParquetRequest,
    _iter_input_paths,
    build_parser,
    main,
    merge_parquet,
)


def _write_parquet(path: Path, values: list[int]) -> None:
    pd.DataFrame({"x": values}).to_parquet(path, index=False)


def test_iter_input_paths_expands_directories_globs_files_and_deduplicates(
    tmp_path: Path,
):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    first = shard_dir / "a.parquet"
    second = shard_dir / "b.parquet"
    ignored = shard_dir / "not_parquet.txt"
    _write_parquet(first, [1])
    _write_parquet(second, [2])
    ignored.write_text("ignore me", encoding="utf-8")

    paths = _iter_input_paths(
        [str(shard_dir), str(shard_dir / "*.parquet"), str(first)]
    )

    assert paths == [first, second]


def test_iter_input_paths_ignores_missing_patterns(tmp_path: Path):
    assert _iter_input_paths([str(tmp_path / "missing*.parquet")]) == []


def test_iter_input_paths_accepts_literal_files_with_glob_metacharacters(
    tmp_path: Path,
):
    literal = tmp_path / "part[1].parquet"
    _write_parquet(literal, [1])

    assert _iter_input_paths([str(literal)]) == [literal]


def test_merge_parquet_rejects_empty_inputs(tmp_path: Path):
    with pytest.raises(SystemExit, match="No Parquet inputs"):
        merge_parquet(
            MergeParquetRequest(
                inputs=[],
                output=tmp_path / "out.parquet",
                source_column=None,
                compression="snappy",
                overwrite=False,
            )
        )


def test_merge_parquet_rejects_output_that_is_also_input(tmp_path: Path):
    shard = tmp_path / "part.parquet"
    _write_parquet(shard, [1])

    with pytest.raises(SystemExit, match="must not be one of the input shards"):
        merge_parquet(
            MergeParquetRequest(
                inputs=[shard],
                output=shard,
                source_column=None,
                compression="snappy",
                overwrite=True,
            )
        )

    assert pd.read_parquet(shard)["x"].tolist() == [1]


def test_merge_parquet_creates_parent_and_overwrites_when_requested(tmp_path: Path):
    first = tmp_path / "a.parquet"
    second = tmp_path / "b.parquet"
    _write_parquet(first, [1, 2])
    _write_parquet(second, [3])
    output = tmp_path / "nested" / "merged.parquet"

    merge_parquet(
        MergeParquetRequest(
            inputs=[first, second],
            output=output,
            source_column="source",
            compression="snappy",
            overwrite=False,
        )
    )
    merged = pd.read_parquet(output)
    assert merged["x"].tolist() == [1, 2, 3]
    assert merged["source"].tolist() == [str(first), str(first), str(second)]

    replacement = tmp_path / "replacement.parquet"
    _write_parquet(replacement, [9])
    merge_parquet(
        MergeParquetRequest(
            inputs=[replacement],
            output=output,
            source_column=None,
            compression="snappy",
            overwrite=True,
        )
    )

    assert pd.read_parquet(output)["x"].tolist() == [9]


def test_merge_parquet_preserves_existing_output_without_overwrite(tmp_path: Path):
    shard = tmp_path / "part.parquet"
    output = tmp_path / "out.parquet"
    _write_parquet(shard, [1])
    _write_parquet(output, [99])

    with pytest.raises(SystemExit, match="already exists"):
        merge_parquet(
            MergeParquetRequest(
                inputs=[shard],
                output=output,
                source_column=None,
                compression="snappy",
                overwrite=False,
            )
        )

    assert pd.read_parquet(output)["x"].tolist() == [99]


def test_parser_defaults_and_main_merge(tmp_path: Path):
    shard = tmp_path / "part.parquet"
    output = tmp_path / "out.parquet"
    _write_parquet(shard, [4, 5])

    parser = build_parser()
    args = parser.parse_args([str(shard), "--output", str(output)])
    assert args.compression == "snappy"
    assert args.source_column is None
    assert args.overwrite is False

    main([str(shard), "--output", str(output)])

    assert pd.read_parquet(output)["x"].tolist() == [4, 5]
