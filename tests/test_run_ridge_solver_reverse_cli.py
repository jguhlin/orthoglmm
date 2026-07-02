from __future__ import annotations

# ruff: noqa: F401
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.run_ridge_solver as ridge_mod
import orthoglmm.solver_runner as solver_runner
from scripts.run_ridge_solver import (
    AsyncProgressLogger,
    build_solver_meta,
    _find_resume_checkpoint,
    _load_resume_rows,
    _maybe_write_checkpoint,
    _resolve_checkpoint_path,
    _solve_count_matrix_rows,
    _solve_for_feature_row,
    _solve_for_predictors,
    _solve_response_pair,
    _solver_covariates_and_weights,
    _solver_pad_target,
    _solver_result_row,
    _use_pc_fallback,
    load_prep_bundle,
    run_count_matrix,
    run_feature_matrix,
    slice_family_chunk,
    solver_input_paths,
    StreamingResultWriter,
    tree_paths_from_args,
    validate_prep_bundle,
    write_checkpoint,
    write_solver_outputs,
)
from orthoglmm.feature_matrix import (
    count_feature_matrix_rows,
    feature_chunk_bounds,
    iter_feature_matrix_rows,
    load_feature_bundle,
)
from orthoglmm.matrix_store import MatrixStore, build_matrix_cache
from orthoglmm.solver_io import (
    AsyncProgressLogger as PackageAsyncProgressLogger,
    StreamingResultWriter as PackageStreamingResultWriter,
    find_resume_checkpoint as package_find_resume_checkpoint,
    load_resume_rows as package_load_resume_rows,
    resolve_checkpoint_path as package_resolve_checkpoint_path,
    write_checkpoint as package_write_checkpoint,
    write_solver_outputs as package_write_solver_outputs,
)
from orthoglmm.solver_cli import build_parser as package_build_parser
from orthoglmm.solver_config import (
    build_solver_meta as package_build_solver_meta,
    solver_input_paths as package_solver_input_paths,
    tree_paths_from_args as package_tree_paths_from_args,
)
from orthoglmm.solver_output import solver_result_row
from orthoglmm.solver_runner import (
    EXACT_RESPONSE_RESULT_CACHE as package_exact_response_result_cache,
    exact_response_cache_key as package_exact_response_cache_key,
    solve_for_feature_row as package_solve_for_feature_row,
    solve_for_predictors as package_solve_for_predictors,
    solve_response_pair as package_solve_response_pair,
    solver_covariates_and_weights as package_solver_covariates_and_weights,
    solver_pad_target as package_solver_pad_target,
    use_pc_fallback as package_use_pc_fallback,
)


def _write_reverse_score_feature_inputs(tmp_path: Path) -> tuple[Path, Path]:
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\tD\tE\tF\n"
        "OG1\t0\t0\t1\t0\t1\t1\n"
        "DUP1\t1\t2\t1\t0\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n",
        encoding="utf-8",
    )
    return matrix, metadata


def _reverse_score_prep() -> dict:
    return {
        "species_list": ["A", "B", "C", "D", "E", "F"],
        "phenotype": np.array([0, 0, 1, 1, 1, 0], dtype=float),
        "phylo_cov": np.eye(6),
        "busco": None,
        "covariates": None,
        "pc_covariates": np.empty((6, 0), dtype=float),
        "bridge_weights": np.ones(6, dtype=float),
        "n_eff": 6.0,
    }


def _reverse_score_feature_args(tmp_path: Path, matrix: Path, metadata: Path) -> Namespace:
    return Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=None,
        build_matrix_cache=False,
        orthofinder_results=None,
        chunk_index=0,
        n_chunks=1,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.1,
        neff_threshold=12.0,
        pad_length=0,
        solver_backend="reverse_score",
        max_pql_dim=512,
        screen_batch_size=2,
    )


def _scalar_reverse_score_feature_rows(
    matrix: Path, metadata: Path, prep: dict, args: Namespace
) -> list[dict]:
    scalar = []
    feature_ids, counts, metadata_by_id = load_feature_bundle(
        matrix, prep["species_list"], metadata_path=metadata, sep="\t"
    )
    for feature_id, row in zip(feature_ids, counts):
        scalar.extend(
            _solve_for_feature_row(
                feature_id=feature_id,
                counts_row=row,
                feature_metadata=metadata_by_id.get(feature_id, {}),
                prep=prep,
                ridge_lambda=args.ridge_lambda,
                neff_threshold=args.neff_threshold,
                rho=0.1,
                pad_length=args.pad_length,
                predictor_source="feature_matrix",
                solver_backend=args.solver_backend,
                max_pql_dim=args.max_pql_dim,
            )
        )
    return scalar


def _assert_reverse_score_rows_match_batch(rows: list[dict], scalar: list[dict]) -> None:
    assert [row["orthogroup_id"] for row in rows] == [
        row["orthogroup_id"] for row in scalar
    ]
    assert [row["test_mode"] for row in rows] == [row["test_mode"] for row in scalar]
    for row, scalar_row in zip(rows, scalar):
        for key in ("beta", "se", "z_score", "wald_p"):
            if np.isfinite(scalar_row[key]):
                assert row[key] == pytest.approx(scalar_row[key])
            else:
                assert np.isnan(row[key])


def test_feature_matrix_reverse_score_batch_matches_scalar_rows(tmp_path: Path):
    matrix, metadata = _write_reverse_score_feature_inputs(tmp_path)
    prep = _reverse_score_prep()
    args = _reverse_score_feature_args(tmp_path, matrix, metadata)

    rows, n_features, generated = run_feature_matrix(
        args,
        prep,
        rho=0.1,
        progress_logger=type("Logger", (), {"put": lambda self, msg: True})(),
    )
    scalar = _scalar_reverse_score_feature_rows(matrix, metadata, prep, args)

    assert n_features == 2
    assert generated == {}
    _assert_reverse_score_rows_match_batch(rows, scalar)


def test_run_on_tree_uses_generated_predictors_and_skips_one_class(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    tree_path = tmp_path / "OG9_tree.txt"
    tree_path.write_text("(A:1,B:1,C:1);", encoding="utf-8")
    prep = {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
    }
    generated = {}

    def fake_generate(tree, species_list):
        generated["species_list"] = list(species_list)
        assert tree is not None
        return np.array([1, 0, 1]), np.array([2, 0, 1])

    def fake_solve_for_predictors(**kwargs):
        assert kwargs["orthogroup_id"] == "OG9"
        assert kwargs["predictor_source"] == "tree"
        np.testing.assert_array_equal(kwargs["predictors"][0], [1, 0, 1])
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    monkeypatch.setattr(rrs, "generate_predictors_from_tree", fake_generate)
    monkeypatch.setattr(rrs, "_solve_for_predictors", fake_solve_for_predictors)

    rows = rrs.run_on_tree(
        tree_path,
        prep,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.2,
        pad_length=8,
    )

    assert rows == [{"orthogroup_id": "OG9"}]
    assert generated["species_list"] == ["A", "B", "C"]

    def raise_one_class(**_kwargs):
        raise ValueError("only one class in phenotype")

    monkeypatch.setattr(rrs, "_solve_for_predictors", raise_one_class)
    assert (
        rrs.run_on_tree(
            tree_path,
            prep,
            ridge_lambda=0.5,
            neff_threshold=12.0,
            rho=0.2,
            pad_length=8,
        )
        == []
    )
    assert "Skipping OG9_tree.txt" in capsys.readouterr().err

    def raise_other_error(**_kwargs):
        raise ValueError("bad predictor shape")

    monkeypatch.setattr(rrs, "_solve_for_predictors", raise_other_error)
    with pytest.raises(ValueError, match="bad predictor shape"):
        rrs.run_on_tree(
            tree_path,
            prep,
            ridge_lambda=0.5,
            neff_threshold=12.0,
            rho=0.2,
            pad_length=8,
        )


def test_main_count_matrix_path_writes_outputs_meta_and_provenance(
    tmp_path: Path, monkeypatch, capsys
):
    import scripts.run_ridge_solver as rrs

    out_csv = tmp_path / "stats.csv"
    out_meta = tmp_path / "solver_meta.json"
    checkpoint = tmp_path / "checkpoints" / "stats.checkpoint.csv"
    checkpoint.parent.mkdir()
    checkpoint.write_text("orthogroup_id,test_mode\nOG1,presence_absence\n")
    args = Namespace(
        prep_npz=str(tmp_path / "prep.npz"),
        count_matrix=str(tmp_path / "counts.tsv"),
        count_matrix_sep="\t",
        gene_tree_list=None,
        gene_tree_glob=None,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho_blend=0.1,
        auto_rho=True,
        pad_length=8,
        chunk_index=0,
        n_chunks=1,
        checkpoint_every=1,
        checkpoint_path=None,
        resume=False,
        out_csv=str(out_csv),
        out_format="csv",
        out_meta=str(out_meta),
        matrix_read_batch_size=20000,
        matrix_cache_layout="dense",
        solver_backend="auto",
        max_pql_dim=512,
    )
    prep = {
        "species_list": ["A", "B"],
        "phylo_cov": np.eye(2),
        "phenotype": np.array([1, 0]),
    }
    provenance = {}

    monkeypatch.setattr(rrs, "load_prep_bundle", lambda _path: prep)
    monkeypatch.setattr(
        rrs, "validate_prep_bundle", lambda loaded: assert_same(loaded, prep)
    )
    monkeypatch.setattr(rrs, "find_optimal_rho", lambda _phylo_cov, target_neff: 0.2)
    monkeypatch.setattr(
        rrs,
        "run_count_matrix",
        lambda _args, _prep, rho, **_kwargs: (
            [
                {
                    "orthogroup_id": "OG1",
                    "test_mode": "presence_absence",
                    "z_score": 1.5,
                }
            ],
            1,
        ),
    )

    def fake_write_provenance(path, **kwargs):
        provenance["path"] = path
        provenance.update(kwargs)

    monkeypatch.setattr(rrs, "write_provenance", fake_write_provenance)

    rrs.main(args)

    assert pd.read_csv(out_csv)["orthogroup_id"].tolist() == ["OG1"]
    meta = pd.read_json(out_meta, typ="series").to_dict()
    assert meta["families_matrix"] == 1
    assert meta["gene_trees"] == 0
    assert meta["rho_blend"] == pytest.approx(0.25)
    assert meta["result_write_mode"] == "stream"
    assert provenance["outputs"] == [
        str(out_csv),
        str(out_meta),
        str(tmp_path / "solver_summary.json"),
        str(checkpoint),
    ]
    assert provenance["extra"]["stage"] == "run_ridge_solver"
    assert "Auto-rho: optimal=0.2000" in capsys.readouterr().out


def assert_same(left, right):
    assert left is right


def test_build_parser_accepts_count_matrix_mode():
    import scripts.run_ridge_solver as rrs

    assert rrs.build_parser is package_build_parser

    args = rrs.build_parser().parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--count-matrix",
            "counts.tsv",
            "--out-format",
            "both",
            "--checkpoint-every",
            "0",
        ]
    )

    assert args.prep_npz == "prep.npz"
    assert args.count_matrix == "counts.tsv"
    assert args.out_format == "both"
    assert args.checkpoint_every == 0
