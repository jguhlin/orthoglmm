"""Compatibility wrapper for ``python -m orthoglmm.merge_parquet``."""

from __future__ import annotations

from orthoglmm.merge_parquet import (
    MergeParquetRequest,
    _iter_input_paths,
    build_parser,
    main,
    merge_parquet,
)

__all__ = [
    "MergeParquetRequest",
    "_iter_input_paths",
    "build_parser",
    "main",
    "merge_parquet",
]


if __name__ == "__main__":
    main()
