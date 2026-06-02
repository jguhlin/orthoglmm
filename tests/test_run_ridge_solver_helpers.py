from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_ridge_solver import (
    AsyncProgressLogger,
    build_solver_meta,
    _find_resume_checkpoint,
    _load_resume_rows,
    _maybe_write_checkpoint,
    _resolve_checkpoint_path,
    _solve_count_matrix_rows,
    _solve_for_predictors,
    _solve_response_pair,
    _solver_covariates_and_weights,
    _solver_pad_target,
    _solver_result_row,
    _use_pc_fallback,
    load_prep_bundle,
    run_count_matrix,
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


def test_async_progress_logger_records_write_errors():
    def broken_printer(_msg):
        raise RuntimeError("print failed")

    logger = AsyncProgressLogger(printer=broken_printer).start()
    assert logger.put("hello")
    logger.close()

    assert logger.write_errors == ["print failed"]


def test_async_progress_logger_reports_full_queue_without_starting_thread():
    logger = AsyncProgressLogger(maxsize=1)

    assert logger.put("first")
    assert not logger.put("second")


def test_resume_rows_and_checkpoint_due_helpers(tmp_path: Path, capsys):
    args = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        resume=False,
        checkpoint_every=2,
    )
    checkpoint = _resolve_checkpoint_path(args)
    assert _load_resume_rows(args, checkpoint) == ([], set(), 0)

    write_checkpoint(
        [
            {"orthogroup_id": "OG1", "test_mode": "presence_absence"},
            {"orthogroup_id": "OG1", "test_mode": "copy_number"},
        ],
        checkpoint,
    )
    args.resume = True
    rows, done, written = _load_resume_rows(args, checkpoint)
    assert len(rows) == 2
    assert done == {"OG1"}
    assert written == 2
    assert "Resume: loaded 2 rows" in capsys.readouterr().out

    class Logger:
        def __init__(self):
            self.messages = []

        def put(self, msg):
            self.messages.append(msg)
            return True

    logger = Logger()
    assert (
        _maybe_write_checkpoint(
            rows=rows,
            checkpoint_path=checkpoint,
            checkpoint_every=3,
            checkpoint_written=2,
            progress_logger=logger,
        )
        == 2
    )
    rows.append({"orthogroup_id": "OG2", "test_mode": "presence_absence"})
    rows.append({"orthogroup_id": "OG2", "test_mode": "copy_number"})
    assert (
        _maybe_write_checkpoint(
            rows=rows,
            checkpoint_path=checkpoint,
            checkpoint_every=2,
            checkpoint_written=2,
            progress_logger=logger,
        )
        == 4
    )
    assert pd.read_csv(checkpoint)["orthogroup_id"].tolist() == [
        "OG1",
        "OG1",
        "OG2",
        "OG2",
    ]
    assert logger.messages[-1].startswith("[solver] checkpoint ->")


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

    parquet_only = tmp_path / "nested" / "stats_only.csv"
    written = write_solver_outputs(df, parquet_only, "parquet")
    assert written == [str(parquet_only.with_suffix(".parquet"))]
    assert pd.read_parquet(parquet_only.with_suffix(".parquet"))[
        "orthogroup_id"
    ].tolist() == ["OG1"]

    parquet_named = tmp_path / "nested" / "already.parquet"
    written = write_solver_outputs(df, parquet_named, "parquet")
    assert written == [str(parquet_named)]

    both_csv = tmp_path / "nested" / "stats_both.csv"
    written = write_solver_outputs(df, both_csv, "both")
    assert written == [str(both_csv), str(both_csv.with_suffix(".parquet"))]
    assert both_csv.exists()
    assert both_csv.with_suffix(".parquet").exists()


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


def test_solver_covariate_weight_and_pad_helpers():
    base = np.arange(6).reshape(3, 2)
    pcs = np.ones((3, 1))
    weights = np.array([0.1, 0.2, 0.3])
    prep = {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "covariates": base,
        "pc_covariates": pcs,
        "bridge_weights": weights,
    }

    extra, selected_weights = _solver_covariates_and_weights(prep, use_pc=False)
    np.testing.assert_array_equal(extra, base)
    np.testing.assert_array_equal(selected_weights, weights)

    extra, selected_weights = _solver_covariates_and_weights(prep, use_pc=True)
    np.testing.assert_array_equal(extra, np.column_stack([base, pcs]))
    assert selected_weights is None

    assert _solver_pad_target(prep, pad_length=0) == 3
    assert _solver_pad_target(prep, pad_length=None) == 3
    assert _solver_pad_target(prep, pad_length=8) == 8


def test_solve_response_pair_runs_unweighted_only_without_pc():
    calls = []

    def fake_solver(x_pheno, y_vec, phylo_cov, **kwargs):
        calls.append(kwargs)
        return {
            "z_beta": 2.0 if kwargs["weights"] is not None else -1.0,
            "method": "fake",
        }

    x_pheno = np.array([1.0, 0.0, 1.0])
    y_vec = np.array([0.0, 1.0, 1.0])
    phylo = np.eye(3)
    weights = np.array([0.2, 0.3, 0.4])

    res_w, res_uw = _solve_response_pair(
        x_pheno=x_pheno,
        y_vec=y_vec,
        phylo_cov=phylo,
        covariates=None,
        weights_used=weights,
        family="bernoulli",
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.1,
        pad_target=8,
        use_pc=False,
        solver_func=fake_solver,
    )

    assert res_w["z_beta"] == 2.0
    assert res_uw["z_beta"] == -1.0
    assert [call["weights"] is not None for call in calls] == [True, False]
    assert {call["pad_to_n"] for call in calls} == {8}

    calls.clear()
    res_w, res_uw = _solve_response_pair(
        x_pheno=x_pheno,
        y_vec=y_vec,
        phylo_cov=phylo,
        covariates=None,
        weights_used=None,
        family="bernoulli",
        ridge_lambda=0.5,
        neff_threshold=12.0,
        rho=0.1,
        pad_target=8,
        use_pc=True,
        solver_func=fake_solver,
    )
    assert res_w is res_uw
    assert len(calls) == 1


def test_solver_result_row_and_solve_for_predictors_with_fake_solver(monkeypatch):
    row = _solver_result_row(
        orthogroup_id="OG1",
        test_mode="presence_absence",
        predictor_source="matrix",
        use_pc=False,
        weights_used=np.ones(3),
        res_w={
            "method": "weighted",
            "beta": 0.5,
            "se_beta": 0.25,
            "z_beta": 2.0,
            "wald_p": 0.04,
            "converged": True,
            "n_eff": 3.0,
            "rho_used": 0.1,
            "solver_method": "pql",
            "solver_iterations": 4,
            "solver_condition": 10.0,
            "transform": "none",
        },
        res_uw={"z_beta": -0.5},
    )
    assert row["solver_model"] == "weighted"
    assert row["model_family"] == "bernoulli"
    assert row["effect"] == 0.5
    assert row["direction"] == "enriched"
    assert row["convergence_status"] == "converged"
    assert row["testable"] is True
    assert row["solver_failed"] is False
    assert row["convergence_warning"] is False
    assert row["bridge_applied"] is True
    assert row["z_score_weighted"] == 2.0
    assert row["z_score_unweighted"] == -0.5

    failed = _solver_result_row(
        orthogroup_id="OG_bad",
        test_mode="presence_absence",
        predictor_source="matrix",
        use_pc=False,
        weights_used=None,
        res_w={
            "beta": float("nan"),
            "z_beta": float("nan"),
            "wald_p": float("nan"),
            "converged": False,
            "n_eff": 1.0,
        },
        res_uw={"z_beta": float("nan")},
        response=np.array([1.0, np.nan, 0.0]),
        phenotype=np.array([1.0, 0.0, 1.0]),
        family="bernoulli",
        neff_threshold=3.0,
    )
    assert failed["direction"] == "unknown"
    assert failed["n_species"] == 3
    assert failed["n_trait_positive"] == 2
    assert failed["n_trait_negative"] == 1
    assert failed["feature_prevalence"] == 0.5
    assert failed["too_rare"] is True
    assert failed["nearly_fixed"] is True
    assert failed["low_effective_sample"] is True
    assert failed["high_missingness"] is True
    assert failed["solver_failed"] is True
    assert failed["convergence_warning"] is True
    assert failed["convergence_status"] == "failed"

    import scripts.run_ridge_solver as rrs

    assembled = {}

    def fake_assemble(phenotype, *, busco_completeness, extra_covariates):
        assembled["phenotype"] = phenotype
        assembled["busco"] = busco_completeness
        assembled["extra_covariates"] = extra_covariates
        return np.asarray(phenotype, float), np.ones((len(phenotype), 1))

    monkeypatch.setattr(rrs, "assemble_design_matrix", fake_assemble)
    calls = []

    def fake_solver(_x_pheno, _y_vec, _phylo_cov, **kwargs):
        calls.append(kwargs)
        return {
            "method": "fake_weighted" if kwargs["weights"] is not None else "fake",
            "beta": 0.1,
            "se_beta": 0.2,
            "z_beta": 3.0 if kwargs["weights"] is not None else 1.0,
            "wald_p": 0.01,
            "converged": True,
            "n_eff": 3.0,
            "rho_used": kwargs["rho_blend"],
            "solver_method": kwargs["family"],
            "solver_iterations": 2,
            "solver_condition": 1.0,
            "transform": "none",
        }

    prep = {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "busco": np.array([0.9, 0.8, 0.7]),
        "covariates": np.ones((3, 1)),
        "pc_covariates": None,
        "bridge_weights": np.array([0.4, 0.5, 0.6]),
        "n_eff": 3.0,
    }
    rows = _solve_for_predictors(
        orthogroup_id="OG9",
        predictors=(np.array([1, 0, 1]), np.array([2, 0, 1])),
        prep=prep,
        ridge_lambda=0.5,
        neff_threshold=1.0,
        rho=0.2,
        pad_length=5,
        predictor_source="matrix",
        solver_func=fake_solver,
    )

    assert [row["test_mode"] for row in rows] == ["presence_absence", "copy_number"]
    assert [row["model_family"] for row in rows] == ["bernoulli", "poisson"]
    assert [row["direction"] for row in rows] == ["enriched", "enriched"]
    assert [row["n_species"] for row in rows] == [3, 3]
    assert [row["n_trait_positive"] for row in rows] == [2, 2]
    assert [row["n_trait_negative"] for row in rows] == [1, 1]
    assert rows[0]["feature_prevalence"] == pytest.approx(2 / 3)
    assert rows[1]["copy_number_mean"] == pytest.approx(1.0)
    assert rows[0]["nearly_fixed"] is True
    assert rows[0]["low_effective_sample"] is False
    assert [row["solver_method"] for row in rows] == ["bernoulli", "poisson"]
    assert all(row["bridge_applied"] for row in rows)
    assert all(row["z_score_weighted"] == 3.0 for row in rows)
    assert all(row["z_score_unweighted"] == 1.0 for row in rows)
    assert [call["family"] for call in calls] == [
        "bernoulli",
        "bernoulli",
        "poisson",
        "poisson",
    ]
    assert {call["pad_to_n"] for call in calls} == {5}
    np.testing.assert_array_equal(assembled["extra_covariates"], np.ones((3, 1)))


def test_solve_count_matrix_rows_skips_resume_and_checkpoints(tmp_path: Path):
    args = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        resume=True,
        checkpoint_every=2,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=8,
    )
    checkpoint = _resolve_checkpoint_path(args)
    write_checkpoint(
        [{"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.0}],
        checkpoint,
    )
    seen = []

    def fake_solve(**kwargs):
        seen.append(kwargs)
        assert kwargs["predictor_source"] == "matrix"
        presence, copy_number = kwargs["predictors"]
        return [
            {
                "orthogroup_id": kwargs["orthogroup_id"],
                "test_mode": "presence_absence",
                "presence_sum": int(presence.sum()),
                "copy_sum": int(copy_number.sum()),
            },
            {"orthogroup_id": kwargs["orthogroup_id"], "test_mode": "copy_number"},
        ]

    class Logger:
        def __init__(self):
            self.messages = []

        def put(self, msg):
            self.messages.append(msg)
            return True

    logger = Logger()
    rows = _solve_count_matrix_rows(
        family_ids=["OG1", "OG2", "OG3"],
        counts=np.array([[1, 0, 1], [0, 0, 0], [2, 0, 1]], dtype=float),
        prep={"species_list": ["A", "B", "C"]},
        args=args,
        rho=0.2,
        checkpoint_path=checkpoint,
        solve_func=fake_solve,
        progress_logger=logger,
        clock=iter([0.0, 1.0, 1.5, 2.0, 3.0, 3.2, 4.0]).__next__,
    )

    assert [call["orthogroup_id"] for call in seen] == ["OG2", "OG3"]
    assert [row["orthogroup_id"] for row in rows] == ["OG1", "OG2", "OG2", "OG3", "OG3"]
    assert logger.messages[0].startswith("[solver] OG 2/3 OG2")
    assert any("checkpoint ->" in msg for msg in logger.messages)
    ckpt = pd.read_csv(checkpoint)
    assert ckpt["orthogroup_id"].tolist() == ["OG1", "OG2", "OG2", "OG3", "OG3"]


def test_run_count_matrix_chunks_and_injects_solver(tmp_path: Path, capsys):
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "orthogroup_id\tA\tB\tC\n" "OG1\t1\t0\t1\n" "OG2\t0\t2\t0\n" "OG3\t1\t1\t1\n",
        encoding="utf-8",
    )
    args = Namespace(
        count_matrix=str(count_matrix),
        count_matrix_sep="\t",
        chunk_index=1,
        n_chunks=2,
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=None,
        checkpoint_every=0,
        resume=False,
        ridge_lambda=0.5,
        neff_threshold=12.0,
        pad_length=0,
    )
    calls = []

    def fake_solve(**kwargs):
        calls.append(kwargs["orthogroup_id"])
        return [{"orthogroup_id": kwargs["orthogroup_id"]}]

    class Logger:
        def put(self, _msg):
            return True

    rows, n_families = run_count_matrix(
        args,
        {"species_list": ["A", "B", "C"]},
        rho=0.1,
        solve_func=fake_solve,
        progress_logger=Logger(),
    )

    assert n_families == 3
    assert calls == ["OG3"]
    assert rows == [{"orthogroup_id": "OG3"}]
    assert "Chunk 1/2: OGs 2-2 (1 total)" in capsys.readouterr().out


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
        lambda _args, _prep, rho: (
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
    assert provenance["outputs"] == [str(out_csv), str(out_meta), str(checkpoint)]
    assert provenance["extra"]["stage"] == "run_ridge_solver"
    assert "Auto-rho: optimal=0.2000" in capsys.readouterr().out


def assert_same(left, right):
    assert left is right


def test_build_parser_accepts_count_matrix_mode():
    import scripts.run_ridge_solver as rrs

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
