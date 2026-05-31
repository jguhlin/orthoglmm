"""Tests for the chunked AMR ridge runner."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


amr = importlib.import_module("scripts.run_amr_solver")


def test_load_prep_normalizes_optional_empty_arrays(tmp_path: Path) -> None:
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A", "B"]),
        covariates=np.empty((2, 0)),
        busco=np.array([]),
        pc_covariates=np.empty((2, 0)),
        n_eff=np.array([3.5]),
    )

    prep = amr.load_prep(prep_path)

    assert prep["species_list"] == ["A", "B"]
    assert prep["covariates"] is None
    assert prep["busco"] is None
    assert prep["pc_covariates"] is None
    assert prep["n_eff"] == 3.5


def test_iter_chunks_respects_start_and_size() -> None:
    paths = [Path(f"tree_{idx}.txt") for idx in range(5)]

    assert list(amr.iter_chunks(paths, chunk_size=2)) == [
        (0, paths[0:2]),
        (1, paths[2:4]),
        (2, paths[4:5]),
    ]
    assert list(amr.iter_chunks(paths, chunk_size=2, start_chunk=1)) == [
        (1, paths[2:4]),
        (2, paths[4:5]),
    ]


def test_run_chunk_delegates_to_ridge_tree_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_run_on_tree(
        tree_path, prep, ridge_lambda, neff_threshold, rho_blend, pad_length
    ):
        calls.append(
            (tree_path, prep, ridge_lambda, neff_threshold, rho_blend, pad_length)
        )
        return [{"orthogroup_id": tree_path.stem, "z_score": 1.0}]

    monkeypatch.setattr(amr.rrs, "run_on_tree", fake_run_on_tree)
    prep = {"species_list": ["A"]}
    args = argparse.Namespace(
        ridge_lambda=0.2,
        neff_threshold=9.0,
        rho_blend=0.3,
        pad_length=128,
    )

    out = amr.run_chunk(0, [Path("OG1_tree.txt"), Path("OG2_tree.txt")], prep, args)

    assert out["orthogroup_id"].tolist() == ["OG1_tree", "OG2_tree"]
    assert calls == [
        (Path("OG1_tree.txt"), prep, 0.2, 9.0, 0.3, 128),
        (Path("OG2_tree.txt"), prep, 0.2, 9.0, 0.3, 128),
    ]


def test_parse_args_accepts_explicit_argv() -> None:
    args = amr.parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--gene-tree-dir",
            "trees",
            "--chunk-size",
            "10",
        ]
    )

    assert args.prep_npz == "prep.npz"
    assert args.gene_tree_dir == "trees"
    assert args.chunk_size == 10


def test_main_writes_chunks_summary_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree_dir = tmp_path / "trees"
    tree_dir.mkdir()
    for name in ("OG1_tree.txt", "OG2_tree.txt", "OG3_tree.txt"):
        (tree_dir / name).write_text("(A:1,B:1);", encoding="utf-8")
    prep_path = tmp_path / "prep.npz"
    prep_path.write_text("unused", encoding="utf-8")
    out_dir = tmp_path / "out"

    monkeypatch.setattr(amr, "load_prep", lambda path: {"loaded_from": str(path)})
    monkeypatch.setattr(
        amr,
        "run_chunk",
        lambda chunk_id, chunk_paths, prep, args: pd.DataFrame(
            {
                "chunk_id": [chunk_id] * len(chunk_paths),
                "orthogroup_id": [p.stem for p in chunk_paths],
            }
        ),
    )

    args = argparse.Namespace(
        prep_npz=str(prep_path),
        gene_tree_dir=str(tree_dir),
        output_dir=str(out_dir),
        chunk_size=2,
        start_chunk=0,
        max_chunks=None,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=0.0,
        pad_length=0,
        overwrite=False,
        summary_name="genome_wide_stats.csv",
    )
    amr.main(args)

    chunk_files = sorted((out_dir / "chunks").glob("chunk_*.csv"))
    assert [p.name for p in chunk_files] == ["chunk_0000.csv", "chunk_0001.csv"]
    combined = pd.read_csv(out_dir / "genome_wide_stats.csv")
    assert combined["orthogroup_id"].tolist() == [
        "OG1_tree",
        "OG2_tree",
        "OG3_tree",
    ]
    assert (out_dir / "genome_wide_stats.parquet").exists()
    meta = json.loads((out_dir / "solver_meta.json").read_text())
    assert meta["prep_npz"] == str(prep_path)
    assert meta["chunks_written"] == 2


def test_main_parses_args_when_not_supplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree_dir = tmp_path / "trees"
    tree_dir.mkdir()
    (tree_dir / "OG1_tree.txt").write_text("(A:1,B:1);", encoding="utf-8")
    out_dir = tmp_path / "out"
    parsed = argparse.Namespace(
        prep_npz=str(tmp_path / "prep.npz"),
        gene_tree_dir=str(tree_dir),
        output_dir=str(out_dir),
        chunk_size=2,
        start_chunk=0,
        max_chunks=None,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=0.0,
        pad_length=0,
        overwrite=False,
        summary_name="genome_wide_stats.csv",
    )

    monkeypatch.setattr(amr, "parse_args", lambda: parsed)
    monkeypatch.setattr(amr, "load_prep", lambda path: {"loaded_from": str(path)})
    monkeypatch.setattr(
        amr,
        "run_chunk",
        lambda chunk_id, chunk_paths, prep, args: pd.DataFrame(
            {"orthogroup_id": [chunk_paths[0].stem], "chunk_id": [chunk_id]}
        ),
    )

    amr.main()

    combined = pd.read_csv(out_dir / "genome_wide_stats.csv")
    assert combined["orthogroup_id"].tolist() == ["OG1_tree"]


def test_main_handles_missing_and_empty_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    tree_dir = tmp_path / "trees"
    tree_dir.mkdir()
    args = argparse.Namespace(
        prep_npz=str(tmp_path / "prep.npz"),
        gene_tree_dir=str(tree_dir),
        output_dir=str(tmp_path / "out"),
        chunk_size=2,
        start_chunk=0,
        max_chunks=None,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=0.0,
        pad_length=0,
        overwrite=False,
        summary_name="genome_wide_stats.csv",
    )
    monkeypatch.setattr(amr, "load_prep", lambda path: {"loaded_from": str(path)})

    with pytest.raises(SystemExit, match="No gene trees found"):
        amr.main(args)

    (tree_dir / "OG1_tree.txt").write_text("(A:1);", encoding="utf-8")
    args.start_chunk = 1
    amr.main(args)
    assert "No chunks processed" in capsys.readouterr().out


def test_main_skips_existing_chunks_and_respects_max_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    tree_dir = tmp_path / "trees"
    tree_dir.mkdir()
    for name in ("OG1_tree.txt", "OG2_tree.txt", "OG3_tree.txt"):
        (tree_dir / name).write_text("(A:1,B:1);", encoding="utf-8")
    out_dir = tmp_path / "out"
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True)
    existing = chunk_dir / "chunk_0000.csv"
    pd.DataFrame({"orthogroup_id": ["OG_PREV"], "chunk_id": [0]}).to_csv(
        existing, index=False
    )
    calls = []

    monkeypatch.setattr(amr, "load_prep", lambda path: {"loaded_from": str(path)})

    def fake_run_chunk(chunk_id, chunk_paths, prep, args):
        calls.append((chunk_id, [p.name for p in chunk_paths]))
        return pd.DataFrame(
            {
                "orthogroup_id": [f"OG_NEW_{chunk_id}"],
                "chunk_id": [chunk_id],
            }
        )

    monkeypatch.setattr(amr, "run_chunk", fake_run_chunk)

    args = argparse.Namespace(
        prep_npz=str(tmp_path / "prep.npz"),
        gene_tree_dir=str(tree_dir),
        output_dir=str(out_dir),
        chunk_size=1,
        start_chunk=0,
        max_chunks=2,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=0.0,
        pad_length=0,
        overwrite=False,
        summary_name="genome_wide_stats.csv",
    )

    amr.main(args)

    assert calls == [(1, ["OG2_tree.txt"])]
    combined = pd.read_csv(out_dir / "genome_wide_stats.csv")
    assert combined["orthogroup_id"].tolist() == ["OG_PREV", "OG_NEW_1"]
    assert "[chunk 0] skipping" in capsys.readouterr().out
