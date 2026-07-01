from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from orthoglmm.solver_config import (
    build_solver_meta,
    is_screen_backend,
    solver_backend_kwargs,
    solver_input_paths,
    tree_paths_from_args,
)


def _args(**overrides):
    base = {
        "prep_npz": "prep.npz",
        "count_matrix": None,
        "feature_matrix": None,
        "feature_metadata": None,
        "orthofinder_results": None,
        "gene_tree_list": None,
        "gene_tree_glob": "*.nwk",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_solver_backend_kwargs_defaults_and_override():
    args = SimpleNamespace(
        solver_backend="pc_ridge",
        max_pql_dim=128,
        pql_iterations=4,
        solver_maxiter=250,
        firth_policy="auto",
        firth_max_iter=31,
        firth_tol=2e-4,
    )

    kwargs = solver_backend_kwargs(args)
    overridden = solver_backend_kwargs(args, solver_backend="exact_pql")

    assert kwargs == {
        "solver_backend": "pc_ridge",
        "max_pql_dim": 128,
        "pql_iterations": 4,
        "solver_maxiter": 250,
        "firth_policy": "auto",
        "firth_max_iter": 31,
        "firth_tol": 2e-4,
    }
    assert overridden["solver_backend"] == "exact_pql"


def test_tree_paths_from_list_and_glob(tmp_path: Path):
    first = tmp_path / "a.nwk"
    second = tmp_path / "b.nwk"
    first.write_text("(A,B);\n", encoding="utf-8")
    second.write_text("(A,C);\n", encoding="utf-8")
    list_file = tmp_path / "trees.txt"
    list_file.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    from_list = tree_paths_from_args(
        SimpleNamespace(gene_tree_list=str(list_file), gene_tree_glob=None)
    )
    from_glob = tree_paths_from_args(
        SimpleNamespace(gene_tree_list=None, gene_tree_glob=str(tmp_path / "*.nwk"))
    )

    assert from_list == [second, first]
    assert from_glob == [first, second]


def test_tree_paths_from_args_rejects_empty_inputs(tmp_path: Path):
    with pytest.raises(ValueError, match="No gene tree files found"):
        tree_paths_from_args(
            SimpleNamespace(
                gene_tree_list=None,
                gene_tree_glob=str(tmp_path / "missing-*.nwk"),
            )
        )


def test_build_solver_meta_includes_solver_and_matrix_modes():
    args = SimpleNamespace(
        ridge_lambda=0.1,
        neff_threshold=12.0,
        auto_rho=True,
        solver_backend="reverse_score",
        max_pql_dim=512,
        pql_iterations=2,
        solver_maxiter=99,
        firth_policy="auto",
        firth_max_iter=17,
        firth_tol=1e-4,
        screen_batch_size=33,
        _feature_matrix_load_mode="stream",
        feature_matrix_read_chunksize=123,
        _matrix_store_mode="cache",
        matrix_read_batch_size=456,
        matrix_cache="cache-dir",
        matrix_cache_layout="sparse",
    )

    meta = build_solver_meta([Path("a.nwk"), Path("b.nwk")], 7, args, rho=0.25)

    assert is_screen_backend(meta["solver_backend"]) is True
    assert meta["gene_trees"] == 2
    assert meta["families_matrix"] == 7
    assert meta["rho_blend"] == 0.25
    assert meta["screen_batch_size"] == 33
    assert meta["feature_matrix_load_mode"] == "stream"
    assert meta["feature_matrix_read_chunksize"] == 123
    assert meta["matrix_store_mode"] == "cache"
    assert meta["matrix_read_batch_size"] == 456
    assert meta["matrix_cache"] == "cache-dir"
    assert meta["matrix_cache_layout"] == "sparse"


def test_solver_input_paths_respects_input_precedence():
    assert solver_input_paths(_args(count_matrix="counts.tsv")) == [
        "prep.npz",
        "counts.tsv",
    ]
    assert solver_input_paths(
        _args(feature_matrix="features.tsv", feature_metadata="meta.tsv")
    ) == ["prep.npz", "features.tsv", "meta.tsv"]
    assert solver_input_paths(_args(orthofinder_results="orthofinder")) == [
        "prep.npz",
        "orthofinder",
    ]
    assert solver_input_paths(_args(gene_tree_list="trees.txt")) == [
        "prep.npz",
        "trees.txt",
    ]
