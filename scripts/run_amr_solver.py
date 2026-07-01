#!/usr/bin/env python3
"""Batch runner for AMR ridge analyses.

Splits a large gene-tree directory into chunks and invokes the ridge solver
sequentially, allowing restarts and chunk-level outputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from orthoglmm.pipeline_io import load_prep_bundle
from scripts import run_ridge_solver as rrs  # type: ignore


@dataclass(frozen=True)
class _ChunkRunContext:
    chunk_dir: Path
    prep: dict
    args: argparse.Namespace


def load_prep(npz_path: Path) -> dict:
    return load_prep_bundle(npz_path)


def iter_chunks(paths: list[Path], chunk_size: int, start_chunk: int = 0):
    chunk_id = start_chunk
    offset = chunk_id * chunk_size
    while offset < len(paths):
        chunk = paths[offset : offset + chunk_size]
        yield chunk_id, chunk
        chunk_id += 1
        offset = chunk_id * chunk_size


def run_chunk(chunk_id: int, chunk_paths: list[Path], prep: dict, args) -> pd.DataFrame:
    rows = []
    for tree_path in chunk_paths:
        rows.extend(
            rrs.run_on_tree(
                tree_path,
                prep,
                args.ridge_lambda,
                args.neff_threshold,
                args.rho_blend,
                args.pad_length,
            )
        )
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chunked runner for AMR ridge analyses")
    p.add_argument("--prep-npz", required=True)
    p.add_argument("--gene-tree-dir", required=True)
    p.add_argument("--output-dir", default="runs/amr_full")
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--start-chunk", type=int, default=0)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--ridge-lambda", type=float, default=0.25)
    p.add_argument("--neff-threshold", type=float, default=15.0)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument("--pad-length", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summary-name", default="genome_wide_stats.csv")
    return p.parse_args(argv)


def _gene_tree_paths(args: argparse.Namespace) -> list[Path]:
    tree_dir = Path(args.gene_tree_dir)
    tree_paths = sorted(tree_dir.glob("*_tree.txt"))
    if not tree_paths:
        raise SystemExit(f"No gene trees found in {tree_dir}")
    return tree_paths


def _chunk_output_dir(args: argparse.Namespace) -> Path:
    out_dir = Path(args.output_dir)
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return chunk_dir


def _process_chunks(
    tree_paths: list[Path],
    context: _ChunkRunContext,
) -> list[Path]:
    processed: list[Path] = []
    total_chunks = 0

    for chunk_id, chunk_paths in iter_chunks(
        tree_paths, context.args.chunk_size, context.args.start_chunk
    ):
        if (
            context.args.max_chunks is not None
            and total_chunks >= context.args.max_chunks
        ):
            break
        chunk_csv = _process_one_chunk(chunk_id, chunk_paths, context)
        processed.append(chunk_csv)
        total_chunks += 1
    return processed


def _process_one_chunk(
    chunk_id: int,
    chunk_paths: list[Path],
    context: _ChunkRunContext,
) -> Path:
    chunk_csv = context.chunk_dir / f"chunk_{chunk_id:04d}.csv"
    if chunk_csv.exists() and not context.args.overwrite:
        print(f"[chunk {chunk_id}] skipping (exists)")
        return chunk_csv
    print(f"[chunk {chunk_id}] running {len(chunk_paths)} gene trees")
    df = run_chunk(chunk_id, chunk_paths, context.prep, context.args)
    df.to_csv(chunk_csv, index=False)
    return chunk_csv


def _write_summary_outputs(
    processed: list[Path], out_dir: Path, summary_name: str
) -> tuple[Path, pd.DataFrame]:
    summary_path = out_dir / summary_name
    combined = pd.concat([pd.read_csv(p) for p in sorted(processed)])
    combined.to_csv(summary_path, index=False)
    combined.to_parquet(summary_path.with_suffix(".parquet"), index=False)
    return summary_path, combined


def _write_solver_meta(
    out_dir: Path, args: argparse.Namespace, processed: list[Path]
) -> None:
    meta = {
        "prep_npz": args.prep_npz,
        "gene_tree_dir": args.gene_tree_dir,
        "chunk_size": args.chunk_size,
        "chunks_written": len(processed),
        "ridge_lambda": args.ridge_lambda,
        "neff_threshold": args.neff_threshold,
        "rho_blend": args.rho_blend,
        "pad_length": args.pad_length,
    }
    (out_dir / "solver_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()
    prep = load_prep(Path(args.prep_npz))
    tree_paths = _gene_tree_paths(args)
    out_dir = Path(args.output_dir)
    chunk_dir = _chunk_output_dir(args)
    processed = _process_chunks(
        tree_paths, _ChunkRunContext(chunk_dir=chunk_dir, prep=prep, args=args)
    )

    if not processed:
        print("No chunks processed; nothing to aggregate.")
        return

    summary_path, combined = _write_summary_outputs(
        processed, out_dir, args.summary_name
    )
    _write_solver_meta(out_dir, args, processed)
    print(
        f"Wrote {summary_path} ({len(combined)} rows) and chunk outputs under {chunk_dir}"
    )


if __name__ == "__main__":
    main()
