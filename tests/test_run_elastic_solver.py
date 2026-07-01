"""Tests for the experimental elastic solver runner."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


elastic = importlib.import_module("scripts.run_elastic_solver")


def _prep() -> dict:
    return {
        "species_list": ["A", "B"],
        "phenotype": np.array([1.0, 0.0]),
        "busco": None,
        "covariates": None,
    }


def test_solve_for_predictors_elastic_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import orthoglmm.solver_elastic as solver_elastic

    calls = []

    def fake_fit(**kwargs):
        calls.append(kwargs)
        if kwargs["family"] == "poisson":
            raise RuntimeError("copy failed")
        return SimpleNamespace(
            beta=0.2,
            se=0.1,
            z=2.0,
            p=0.05,
            converged=True,
            hessian_ok=True,
            sigma=0.3,
            branch_penalty=0.01,
            branch_summary={
                "n_stretched": 2,
                "n_shrunk": 1,
                "mean_abs_stretch": 0.4,
                "max_stretch": 1.5,
                "min_stretch": 0.5,
                "rms_stretch": 0.6,
            },
        )

    monkeypatch.setattr(solver_elastic, "fit_glmm_laplace_elastic", fake_fit)

    with pytest.warns(UserWarning, match="Failed to fit elastic model"):
        rows = elastic._solve_for_predictors_elastic(
            orthogroup_id="OG1",
            predictors=(np.array([1, 0]), np.array([1, 2])),
            prep=_prep(),
            elastic_kernel=object(),
            branch_penalty_weight=0.2,
            pad_length=None,
            predictor_source="test",
        )

    assert [row["test_mode"] for row in rows] == ["presence_absence", "copy_number"]
    assert rows[0]["solver_model"] == "elastic"
    assert rows[0]["z_score"] == 2.0
    assert rows[0]["n_branches_stretched"] == 2
    assert rows[1]["converged"] is False
    assert rows[1]["error"] == "copy failed"
    assert [call["family"] for call in calls] == ["bernoulli", "poisson"]
    assert calls[0]["branch_penalty_weight"] == 0.2


def test_run_on_tree_generates_predictors_and_uses_tree_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree_path = tmp_path / "OG123_tree.txt"
    tree_path.write_text("(A:1,B:1);", encoding="utf-8")
    calls = {}

    monkeypatch.setattr(
        elastic,
        "generate_predictors_from_tree",
        lambda tree, species: (np.array([1, 0]), np.array([2, 0])),
    )

    def fake_solve(**kwargs):
        calls.update(kwargs)
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    monkeypatch.setattr(elastic, "_solve_for_predictors_elastic", fake_solve)

    rows = elastic.run_on_tree(tree_path, _prep(), object(), 0.3)

    assert rows == [{"orthogroup_id": "OG123"}]
    assert calls["orthogroup_id"] == "OG123"
    assert calls["predictor_source"] == "tree"
    assert calls["branch_penalty_weight"] == 0.3


def test_main_writes_outputs_metadata_and_branch_scalars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A", "B"]),
        phenotype=np.array([1.0, 0.0]),
        covariates=np.empty((2, 0)),
        busco=np.array([]),
    )
    tree_a = tmp_path / "OG1_tree.txt"
    tree_b = tmp_path / "OG2_tree.txt"
    tree_a.write_text("(A:1,B:1);", encoding="utf-8")
    tree_b.write_text("(A:1,B:1);", encoding="utf-8")

    class FakeKernel:
        n_nodes = 3
        n_branches = 2

        def __init__(self, path, preserve_underscores=True):
            self.path = path
            self.preserve_underscores = preserve_underscores

    monkeypatch.setattr(elastic, "ElasticPhyloKernel", FakeKernel)
    monkeypatch.setattr(
        elastic,
        "run_on_tree",
        lambda tree_path, prep, kernel, branch_penalty: [
            {
                "orthogroup_id": tree_path.name.replace("_tree.txt", ""),
                "test_mode": "presence_absence",
                "z_score": 1.0,
                "converged": True,
                "n_branches_stretched": 1,
                "n_branches_shrunk": 0,
                "branch_scalars": [0.1, 0.2],
                "branch_stretch_factors": [1.1, 1.2],
            }
        ],
    )

    out_csv = tmp_path / "out" / "elastic.csv"
    out_meta = tmp_path / "out" / "elastic_meta.json"
    args = argparse.Namespace(
        prep_npz=str(prep_path),
        species_tree="species.nwk",
        tree_glob=str(tmp_path / "*_tree.txt"),
        tree_list=None,
        count_matrix=None,
        count_matrix_sep=None,
        branch_penalty=0.4,
        save_branch_scalars=True,
        out_csv=str(out_csv),
        out_format="both",
        out_meta=str(out_meta),
    )
    elastic.main(args)

    out_df = pd.read_csv(out_csv)
    assert out_df["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert out_csv.with_suffix(".parquet").exists()
    assert (out_csv.parent / "branch_scalars.parquet").exists()
    meta = json.loads(out_meta.read_text())
    assert meta == {
        "gene_trees": 2,
        "solver_type": "elastic",
        "species_tree": "species.nwk",
        "branch_penalty_weight": 0.4,
        "n_nodes": 3,
        "n_branches": 2,
    }
    assert "Converged: 2 (100.0%)" in capsys.readouterr().out


def test_main_handles_tree_list_errors_and_count_matrix_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A", "B"]),
        phenotype=np.array([1.0, 0.0]),
        covariates=np.empty((2, 0)),
        busco=np.array([]),
    )

    class FakeKernel:
        n_nodes = 1
        n_branches = 0

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(elastic, "ElasticPhyloKernel", FakeKernel)
    base = dict(
        prep_npz=str(prep_path),
        species_tree="species.nwk",
        tree_glob=None,
        tree_list=None,
        count_matrix=None,
        count_matrix_sep=None,
        branch_penalty=0.1,
        save_branch_scalars=False,
        out_csv=str(tmp_path / "elastic.csv"),
        out_format="csv",
        out_meta=str(tmp_path / "meta.json"),
    )

    with pytest.raises(ValueError, match="No gene trees found"):
        elastic.main(argparse.Namespace(**base))

    count_args = argparse.Namespace(**{**base, "count_matrix": "counts.tsv"})
    with pytest.raises(NotImplementedError, match="Count matrix mode"):
        elastic.main(count_args)

    tree_path = tmp_path / "OG1_tree.txt"
    tree_path.write_text("(A:1,B:1);", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree_path}\n", encoding="utf-8")
    monkeypatch.setattr(
        elastic,
        "run_on_tree",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bad tree")),
    )
    list_args = argparse.Namespace(**{**base, "tree_list": str(tree_list)})
    with pytest.warns(UserWarning, match="Failed to process"):
        elastic.main(list_args)
    assert Path(list_args.out_csv).exists()
    assert Path(list_args.out_csv).read_text(encoding="utf-8") == "\n"


def test_build_parser_requires_tree_source() -> None:
    parser = elastic.build_parser()
    args = parser.parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--species-tree",
            "species.nwk",
            "--tree-glob",
            "*.nwk",
        ]
    )

    assert args.prep_npz == "prep.npz"
    assert args.tree_glob == "*.nwk"
    assert args.branch_penalty == 0.1
    assert args.out_csv == "genome_wide_elastic_stats.csv"
    assert args.out_format == "csv"
    assert args.out_meta == "elastic_solver_meta.json"
