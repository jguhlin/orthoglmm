from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_ridge_solver import (
    build_solver_meta,
    _find_resume_checkpoint,
    _resolve_checkpoint_path,
    _use_pc_fallback,
    load_prep_bundle,
    slice_family_chunk,
    solver_input_paths,
    tree_paths_from_args,
    validate_prep_bundle,
    write_checkpoint,
    write_solver_outputs,
)


def _write_prep(path: Path, **overrides) -> None:
    payload = {
        "species_list": np.array(["A", "B", "C"], dtype=str),
        "phylo_cov": np.eye(3, dtype=float),
        "phenotype": np.array([1.0, 0.0, 1.0], dtype=float),
        "busco": np.array([], dtype=float),
        "covariates": np.empty((3, 0), dtype=float),
        "pc_covariates": np.empty((3, 0), dtype=float),
        "bridge_weights": np.ones(3, dtype=float),
        "n_eff": np.array([2.5], dtype=float),
    }
    payload.update(overrides)
    np.savez(path, **payload)


def test_load_and_validate_prep_bundle_normalizes_empty_optional_arrays(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    _write_prep(prep_path)

    prep = load_prep_bundle(prep_path)
    validate_prep_bundle(prep)

    assert prep["species_list"] == ["A", "B", "C"]
    assert prep["busco"] is None
    assert prep["covariates"] is None
    assert prep["pc_covariates"] is None
    assert prep["n_eff"] == 2.5


def test_validate_prep_bundle_reports_alignment_errors(tmp_path: Path):
    prep_path = tmp_path / "bad_prep.npz"
    _write_prep(prep_path, phylo_cov=np.eye(2), n_eff=np.array(4.0))
    prep = load_prep_bundle(prep_path)

    with pytest.raises(ValueError, match="Mismatch between phylo_cov shape"):
        validate_prep_bundle(prep)

    prep["phylo_cov"] = np.eye(3)
    prep["phenotype"] = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="Mismatch between phenotype length"):
        validate_prep_bundle(prep)

    with pytest.raises(ValueError, match="missing required keys"):
        validate_prep_bundle({"species_list": ["A"]})


def test_pc_fallback_requires_pcs_and_low_neff():
    prep = {"pc_covariates": np.ones((3, 2)), "n_eff": 4.0}
    assert _use_pc_fallback(prep, neff_threshold=5.0)
    assert not _use_pc_fallback(prep, neff_threshold=3.0)
    assert not _use_pc_fallback({"pc_covariates": None, "n_eff": 1.0}, 5.0)
    assert not _use_pc_fallback({"pc_covariates": np.empty((3, 0)), "n_eff": 1.0}, 5.0)


def test_checkpoint_path_resolution_and_legacy_resume(tmp_path: Path, capsys):
    args = Namespace(out_csv=str(tmp_path / "stats.csv"), checkpoint_path=None)
    preferred = _resolve_checkpoint_path(args)
    assert preferred == tmp_path / "checkpoints" / "stats.checkpoint.csv"

    explicit = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=str(tmp_path / "custom.csv"),
    )
    assert _resolve_checkpoint_path(explicit) == tmp_path / "custom.csv"

    legacy = tmp_path / "stats.checkpoint.csv"
    legacy.write_text("orthogroup_id,test_mode\nOG1,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == legacy
    assert "legacy sibling checkpoint" in capsys.readouterr().err

    preferred.parent.mkdir()
    preferred.write_text("orthogroup_id,test_mode\nOG2,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == preferred


def test_write_checkpoint_replaces_atomically_and_cleans_temp(tmp_path: Path):
    checkpoint = tmp_path / "nested" / "solver.checkpoint.csv"
    write_checkpoint(
        [
            {"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.2},
            {"orthogroup_id": "OG1", "test_mode": "copy_number", "z_score": -0.4},
        ],
        checkpoint,
    )
    first = pd.read_csv(checkpoint)
    assert first["test_mode"].tolist() == ["presence_absence", "copy_number"]

    write_checkpoint(
        [{"orthogroup_id": "OG2", "test_mode": "copy_number", "z_score": 0.0}],
        checkpoint,
    )
    second = pd.read_csv(checkpoint)
    assert second["orthogroup_id"].tolist() == ["OG2"]
    assert not list(checkpoint.parent.glob(".*.tmp-*"))


def test_slice_family_chunk_handles_full_and_empty_chunks():
    family_ids = ["OG1", "OG2", "OG3", "OG4", "OG5"]
    counts = np.arange(10).reshape(5, 2)

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 1, 3)
    assert ids == ["OG3", "OG4"]
    assert start == 2
    assert end == 4
    np.testing.assert_array_equal(chunk, counts[2:4])

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 9, 3)
    assert ids == []
    assert start == 18
    assert end == 5
    assert chunk.shape == (0, 2)

    ids, chunk, start, end = slice_family_chunk(family_ids, counts, 0, 1)
    assert ids == family_ids
    assert start == 0
    assert end == len(family_ids)
    np.testing.assert_array_equal(chunk, counts)


def test_tree_paths_from_args_reads_list_and_glob(tmp_path: Path):
    first = tmp_path / "OG1_tree.txt"
    second = tmp_path / "OG2_tree.txt"
    first.write_text("(A,B);\n", encoding="utf-8")
    second.write_text("(A,C);\n", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    args = Namespace(gene_tree_list=str(tree_list), gene_tree_glob=None)
    assert tree_paths_from_args(args) == [second, first]

    args = Namespace(gene_tree_list=None, gene_tree_glob=str(tmp_path / "*_tree.txt"))
    assert tree_paths_from_args(args) == [first, second]

    args = Namespace(gene_tree_list=None, gene_tree_glob=str(tmp_path / "missing*.txt"))
    with pytest.raises(ValueError, match="No gene tree files"):
        tree_paths_from_args(args)


def test_write_solver_outputs_respects_format_and_creates_parent(tmp_path: Path):
    df = pd.DataFrame({"orthogroup_id": ["OG1"], "z_score": [1.2]})
    out_csv = tmp_path / "nested" / "stats.csv"

    written = write_solver_outputs(df, out_csv, "csv")

    assert written == [str(out_csv)]
    assert pd.read_csv(out_csv)["orthogroup_id"].tolist() == ["OG1"]


def test_build_solver_meta_and_input_paths():
    args = Namespace(
        prep_npz="prep.npz",
        count_matrix="counts.tsv",
        gene_tree_list=None,
        gene_tree_glob=None,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        auto_rho=True,
    )

    meta = build_solver_meta([Path("OG1_tree.txt")], 4, args, rho=0.3)

    assert meta == {
        "gene_trees": 1,
        "families_matrix": 4,
        "ridge_lambda": 0.5,
        "neff_threshold": 12.0,
        "rho_blend": 0.3,
        "auto_rho": True,
    }
    assert solver_input_paths(args) == ["prep.npz", "counts.tsv"]

    args.count_matrix = None
    args.gene_tree_list = "trees.txt"
    assert solver_input_paths(args) == ["prep.npz", "trees.txt"]

    args.gene_tree_list = None
    args.gene_tree_glob = "*_tree.txt"
    assert solver_input_paths(args) == ["prep.npz", "*_tree.txt"]
