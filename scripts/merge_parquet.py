"""Merge Parquet shards emitted by the solver or calibrator utilities.

This helper keeps memory usage bounded by streaming each shard into a single
output file. By default we preserve the column schema exactly as it appears in
the first shard, but you can optionally append a column with the shard source
path so downstream QC knows where rows originated.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import List


def _iter_input_paths(patterns: List[str]) -> list[Path]:
    """Expand directories/globs into a deduplicated, sorted file list."""

    seen: dict[Path, Path] = {}
    for pattern in patterns:
        path = Path(pattern)
        matches: list[Path] = []
        if path.is_dir():
            matches = sorted(path.glob("*.parquet"))
        else:
            globbed = [Path(p) for p in glob.glob(pattern)]
            if globbed:
                matches = sorted(globbed)
            elif path.exists():
                matches = [path]
        for match in matches:
            if match.is_file():
                seen.setdefault(match.resolve(), match)
    ordered = [seen[key] for key in sorted(seen.keys())]
    return ordered


def _validate_merge_request(inputs: list[Path], output: Path, overwrite: bool) -> None:
    if not inputs:
        raise SystemExit(
            "No Parquet inputs discovered; supply files, directories, or glob patterns."
        )

    output_resolved = output.resolve()
    input_resolved = {path.resolve() for path in inputs}
    if output_resolved in input_resolved:
        raise SystemExit("Output path must not be one of the input shards.")

    if output.exists():
        if not overwrite:
            raise SystemExit(
                f"Output already exists: {output}. Pass --overwrite to replace it."
            )
        output.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)


def _append_source_column(table, source_column: str | None, path: Path):
    if not source_column:
        return table
    import pyarrow as pa  # type: ignore

    src = pa.array([str(path)] * table.num_rows)
    return table.append_column(source_column, src)


def _write_tables(
    inputs: list[Path], output: Path, source_column: str | None, compression: str
) -> int:
    import pyarrow.parquet as pq  # type: ignore

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    try:
        for path in inputs:
            table = pq.read_table(path)
            table = _append_source_column(table, source_column, path)
            if writer is None:
                writer = pq.ParquetWriter(
                    str(output), table.schema, compression=compression
                )
            writer.write_table(table)
            total_rows += table.num_rows
            print(f"Appended {table.num_rows} rows from {path}")
    finally:
        if writer is not None:
            writer.close()
    return total_rows


def merge_parquet(
    inputs: list[Path],
    output: Path,
    source_column: str | None,
    compression: str,
    overwrite: bool,
) -> None:
    _validate_merge_request(inputs, output, overwrite)

    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:  # pragma: no cover - pyarrow is part of the pixi env
        raise SystemExit(
            "pyarrow is required to merge Parquet shards; install pyarrow and retry."
        ) from exc

    total_rows = _write_tables(inputs, output, source_column, compression)
    print(f"Wrote {total_rows} rows to {output}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Merge multiple Parquet shards into one file"
    )
    p.add_argument(
        "inputs",
        nargs="+",
        help="Parquet files, directories, or glob patterns (e.g., runs/*/*stats.parquet)",
    )
    p.add_argument("--output", required=True, help="Destination Parquet file")
    p.add_argument(
        "--source-column",
        default=None,
        help="Optional column name capturing the shard path for each row",
    )
    p.add_argument(
        "--compression",
        default="snappy",
        help="Parquet compression codec (default: snappy)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output file if it already exists",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    inputs = _iter_input_paths(args.inputs)
    merge_parquet(
        inputs, Path(args.output), args.source_column, args.compression, args.overwrite
    )


if __name__ == "__main__":
    main()
