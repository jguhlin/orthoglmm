from __future__ import annotations

import json
import sys
from pathlib import Path

import dendropy
import numpy as np
import pandas as pd
import pytest

from orthoglmm import __dir__ as orthoglmm_dir
from orthoglmm import pad_to_length
from orthoglmm.phylo_relatedness.phylo_relatedness import (
    build_patristic_distance_matrix,
    convert_distances_to_covariances,
    load_phylogenetic_tree,
    project_to_psd,
)
from orthoglmm.predictors import (
    generate_reconciliation_predictors,
    get_species_for_node,
)
from orthoglmm.print_top_candidates import (
    MAIN_CANDIDATE_COLUMNS,
    NODE_CANDIDATE_COLUMNS,
    _read_optional_csv,
    main as print_top_main,
    top_candidates,
)
from orthoglmm.scan_fingerprints import load, main as scan_fingerprints_main
from orthoglmm.scan_fingerprints import scan_fingerprints
from scripts import prepare_data
from scripts.merge_parquet import MergeParquetRequest, _iter_input_paths, merge_parquet
from scripts.prepare_data import build_parser as build_prepare_parser
from scripts.prepare_data import main as prepare_data_main
from scripts.summarize_candidates import build_parser as build_summary_parser
from scripts.summarize_candidates import main as summarize_candidates
from scripts.validate_count_matrix import (
    CountMatrixValidationRequest,
    validate_count_matrix,
)
from scripts.validate_count_matrix import main as validate_count_matrix_main


def test_package_lazy_export_and_dir_include_solver_symbols():
    assert "simple_smoke_test" in orthoglmm_dir()
    np.testing.assert_array_equal(
        np.asarray(pad_to_length(np.array([1, 2]), 4, -1)), [1, 2, -1, -1]
    )


def test_scan_fingerprints_marks_duplicate_hashes_and_bad_json(tmp_path: Path):
    one = tmp_path / "OG1.json"
    two = tmp_path / "OG2.json"
    bad = tmp_path / "bad.json"
    payload = {
        "input_fingerprint": {
            "sha256": "same",
            "summary": {"n_species": 3, "presence_sum": 2, "copynumber_sum": 4},
        },
        "environment": {"python": "3.12", "jax": "0.4", "jaxlib": "0.4"},
    }
    one.write_text(json.dumps({"orthogroup_id": "OG1", **payload}))
    two.write_text(json.dumps({"orthogroup_id": "OG2", **payload}))
    bad.write_text("{not valid json")

    assert load(bad)["orthogroup_id"] == "bad"
    df = scan_fingerprints([one, two, bad])

    duplicated = df[df["sha256"] == "same"].sort_values("orthogroup_id")
    assert duplicated["dup_count"].tolist() == [2, 2]
    assert duplicated["n_species"].tolist() == [3, 3]
    assert df.loc[df["orthogroup_id"] == "bad", "dup_count"].isna().all()


def test_scan_fingerprints_main_writes_csv_and_handles_empty_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "scan.csv"
    payload = {
        "orthogroup_id": "OG1",
        "input_fingerprint": {"sha256": "unique"},
        "environment": {},
    }
    (tmp_path / "OG1.json").write_text(json.dumps(payload))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scan_fingerprints",
            "--glob",
            str(tmp_path / "OG*.json"),
            "--out",
            str(out),
        ],
    )

    scan_fingerprints_main()

    assert pd.read_csv(out)["orthogroup_id"].tolist() == ["OG1"]
    assert "No duplicate input fingerprints" in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "argv",
        ["scan_fingerprints", "--glob", str(tmp_path / "missing*.json")],
    )
    scan_fingerprints_main()
    assert "No files matched" in capsys.readouterr().out


def test_scan_fingerprints_main_reports_duplicate_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "scan_dups.csv"
    for og in ("OG1", "OG2"):
        (tmp_path / f"{og}.json").write_text(
            json.dumps(
                {
                    "orthogroup_id": og,
                    "input_fingerprint": {"sha256": "same"},
                    "environment": {},
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scan_fingerprints",
            "--glob",
            str(tmp_path / "OG*.json"),
            "--out",
            str(out),
        ],
    )

    scan_fingerprints_main()

    assert pd.read_csv(out)["dup_count"].tolist() == [2, 2]
    assert "duplicate input fingerprints across 1 hashes" in capsys.readouterr().out


def test_top_candidates_selects_present_columns_and_validates_priority(tmp_path: Path):
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "priority": [0.1, 3.0, 2.0],
            "effect": [1.0, 2.0, 3.0],
            "unused": ["x", "y", "z"],
        }
    )

    top = top_candidates(df, MAIN_CANDIDATE_COLUMNS, top=2)

    assert top["orthogroup_id"].tolist() == ["OG2", "OG3"]
    assert list(top.columns) == ["orthogroup_id", "effect", "priority"]
    assert _read_optional_csv(str(tmp_path / "missing.csv")).empty
    assert top_candidates(pd.DataFrame(), MAIN_CANDIDATE_COLUMNS, top=5).empty
    with pytest.raises(ValueError, match="priority"):
        top_candidates(df.drop(columns=["priority"]), MAIN_CANDIDATE_COLUMNS, 1)


def test_print_top_candidates_main_prints_main_and_node_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    main_csv = tmp_path / "main.csv"
    node_csv = tmp_path / "nodes.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "effect": [0.1, 0.2],
            "priority": [1.0, 3.0],
        }
    ).to_csv(main_csv, index=False)
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1"],
            "node_id": ["n1"],
            "priority": [2.0],
        }
    ).to_csv(node_csv, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "print_top_candidates",
            "--main",
            str(main_csv),
            "--nodes",
            str(node_csv),
            "--top",
            "1",
        ],
    )

    print_top_main()

    out = capsys.readouterr().out
    assert "Top main-test candidates" in out
    assert "Top node candidates" in out
    assert "OG2" in out
    assert "OG1" in out


def test_print_top_candidates_main_handles_single_or_empty_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    node_csv = tmp_path / "nodes.csv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG9"],
            "node_id": ["n9"],
            "priority": [4.0],
        }
    ).to_csv(node_csv, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "print_top_candidates",
            "--main",
            str(tmp_path / "missing-main.csv"),
            "--nodes",
            str(node_csv),
            "--top",
            "1",
        ],
    )
    print_top_main()
    out = capsys.readouterr().out
    assert "Top main-test candidates" not in out
    assert "Top node candidates" in out
    assert "OG9" in out

    assert top_candidates(
        pd.DataFrame({"orthogroup_id": ["OG10"], "priority": [1.0]}),
        NODE_CANDIDATE_COLUMNS,
        top=1,
    )["orthogroup_id"].tolist() == ["OG10"]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "print_top_candidates",
            "--main",
            str(tmp_path / "missing-main.csv"),
            "--nodes",
            str(tmp_path / "missing-nodes.csv"),
        ],
    )
    print_top_main()
    assert capsys.readouterr().out == ""


def test_phylo_relatedness_matrix_and_psd_projection(tmp_path: Path):
    tree_file = tmp_path / "tree.nwk"
    tree_file.write_text("((A:1,B:1):2,C:3);")

    tree = load_phylogenetic_tree(str(tree_file))
    distances = build_patristic_distance_matrix(tree)
    cov = convert_distances_to_covariances(distances)

    assert distances.shape == (3, 3)
    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0.0)
    assert np.allclose(np.diag(cov), 1.0)
    np.testing.assert_array_equal(
        convert_distances_to_covariances(np.zeros((1, 1))), np.eye(1)
    )

    projected = np.asarray(
        project_to_psd(np.array([[1.0, 2.0], [2.0, 1.0]]), epsilon=0.05)
    )
    assert np.linalg.eigvalsh(projected).min() >= 0.049


def test_predictor_node_species_and_empty_reconciliation(tmp_path: Path):
    tree = dendropy.Tree.get(
        data="((A_a|gene1:1,B_b_extra|gene2:1):1,C_c_g1:1);",
        schema="newick",
        preserve_underscores=True,
    )
    internal = next(
        node
        for node in tree.postorder_node_iter()
        if len(list(node.child_node_iter())) == 2
    )

    assert get_species_for_node(None) == []
    assert get_species_for_node(internal) == ["A_a", "B_b"]

    species_tree = tmp_path / "species.nwk"
    gene_tree = tmp_path / "gene.nwk"
    species_tree.write_text("(A_a:1,B_b:1);")
    gene_tree.write_text("(A_a:1,B_b:1);")
    assert generate_reconciliation_predictors(
        str(species_tree), str(gene_tree), ["A_a", "B_b"]
    ) == (
        None,
        None,
    )


def test_validate_count_matrix_direct_error_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    species = tmp_path / "species.txt"
    species.write_text("A\nB\n")
    counts = tmp_path / "counts.tsv"
    counts.write_text("OG\tA\tB\nOG1\t1\tinf\n")

    assert (
        validate_count_matrix(
            CountMatrixValidationRequest(
                count_matrix=str(counts),
                species_list_file=str(species),
                sep="\t",
            )
        )
        == 1
    )
    assert "NaN or infinite" in capsys.readouterr().out

    empty_species = tmp_path / "empty.txt"
    empty_species.write_text("")
    assert (
        validate_count_matrix(
            CountMatrixValidationRequest(
                count_matrix=str(counts),
                species_list_file=str(empty_species),
                sep="\t",
            )
        )
        == 1
    )
    assert "species_list is empty" in capsys.readouterr().out

    one_column = tmp_path / "one_column.tsv"
    one_column.write_text("OG\nOG1\n")
    assert (
        validate_count_matrix(
            CountMatrixValidationRequest(
                count_matrix=str(one_column),
                species_list_file=str(species),
                sep="\t",
            )
        )
        == 1
    )
    assert "at least 2 columns" in capsys.readouterr().out


def test_validate_count_matrix_success_warnings_and_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    species = tmp_path / "species.txt"
    species.write_text("A\nB\nC\n")
    counts = tmp_path / "counts.tsv"
    counts.write_text("OG\tA\tB\tX\nOG1\t1\t-1\t2\n")
    pheno = tmp_path / "pheno.tsv"
    pheno.write_text("Taxon\tTrait\nA\t1\n")

    rc = validate_count_matrix(
        CountMatrixValidationRequest(
            count_matrix=str(counts),
            species_list_file=str(species),
            phenotype_file=str(pheno),
            phenotype_species_col="Species",
            sep="\t",
        )
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Missing (first 10): C" in out
    assert "Extra (first 10): X" in out
    assert "negative values" in out
    assert "phenotype file missing 'Species'" in out

    pheno.write_text("Species\tTrait\nA\t1\nB\t0\n")
    with pytest.raises(SystemExit) as exc:
        validate_count_matrix_main(
            [
                "--count-matrix",
                str(counts),
                "--species-list",
                str(species),
                "--phenotype-file",
                str(pheno),
                "--sep",
                "\t",
            ]
        )
    assert exc.value.code == 0
    assert "Species missing from phenotype table: 1" in capsys.readouterr().out

    clean_counts = tmp_path / "clean_counts.tsv"
    clean_counts.write_text("OG\tA\tB\tC\nOG1\t1\t0\t2\n")
    pheno.write_text("Species\tTrait\nA\t1\nB\t0\nC\t1\n")
    assert (
        validate_count_matrix(
            CountMatrixValidationRequest(
                count_matrix=str(clean_counts),
                species_list_file=str(species),
                phenotype_file=str(pheno),
                sep="\t",
            )
        )
        == 0
    )
    assert "Species missing from phenotype table: 0" in capsys.readouterr().out


def test_merge_parquet_helpers_and_summary_script(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    first = shard_dir / "part1.parquet"
    second = shard_dir / "part2.parquet"
    pd.DataFrame({"x": [1, 2]}).to_parquet(first)
    pd.DataFrame({"x": [3]}).to_parquet(second)

    assert _iter_input_paths([str(shard_dir), str(first)]) == [first, second]
    merged = tmp_path / "merged.parquet"
    merge_parquet(
        MergeParquetRequest(
            inputs=[first, second],
            output=merged,
            source_column="source",
            compression="snappy",
            overwrite=False,
        )
    )
    merged_df = pd.read_parquet(merged)
    assert merged_df["x"].tolist() == [1, 2, 3]
    assert merged_df["source"].str.endswith(".parquet").all()

    with pytest.raises(SystemExit, match="already exists"):
        merge_parquet(
            MergeParquetRequest(
                inputs=[first],
                output=merged,
                source_column=None,
                compression="snappy",
                overwrite=False,
            )
        )

    genome = tmp_path / "genome.csv"
    simple = tmp_path / "simple.csv"
    rich = tmp_path / "rich.csv"
    genome.write_text("orthogroup_id,p\nOG1,0.1\n")
    simple.write_text("orthogroup_id,p\nOG2,0.2\n")
    rich.write_text("orthogroup_id,p\nOG3,0.3\n")
    out_dir = tmp_path / "summary"
    args = build_summary_parser().parse_args(
        [
            "--genome-wide",
            str(genome),
            "--top-simple",
            str(simple),
            "--top-rich",
            str(rich),
            "--out-dir",
            str(out_dir),
        ]
    )
    summarize_candidates(args)
    assert pd.read_csv(out_dir / "genome_wide_stats.csv")["orthogroup_id"].tolist() == [
        "OG1"
    ]
    assert pd.read_csv(out_dir / "top_candidates_rich.csv")[
        "orthogroup_id"
    ].tolist() == ["OG3"]


def test_prepare_data_main_writes_npz_meta_and_provenance(tmp_path: Path):
    species = tmp_path / "species.txt"
    species.write_text("A\nB\nC\n")
    cov = tmp_path / "cov.txt"
    cov.write_text("1 0.2 0.1\n0.2 1 0.3\n0.1 0.3 1\n")
    phenotype = tmp_path / "traits.tsv"
    phenotype.write_text(
        "Species\tTrait\tBUSCO\tGC\n"
        "A\tyes\t95\t0.41\n"
        "B\tno\t90\t0.38\n"
        "C\ttrue\t85\t0.44\n"
    )
    out_prefix = tmp_path / "prep"
    args = build_prepare_parser().parse_args(
        [
            "--species-list",
            str(species),
            "--cov-matrix",
            str(cov),
            "--phenotype-file",
            str(phenotype),
            "--phenotype-column",
            "Trait",
            "--busco-column",
            "BUSCO",
            "--covariate-columns",
            "GC",
            "--pc-k",
            "2",
            "--out-prefix",
            str(out_prefix),
        ]
    )

    prepare_data_main(args)

    bundle = np.load(str(out_prefix) + ".npz")
    meta = json.loads((tmp_path / "prep_meta.json").read_text())
    provenance = json.loads((tmp_path / "prep_provenance.json").read_text())
    assert bundle["species_list"].tolist() == ["A", "B", "C"]
    assert bundle["phenotype"].tolist() == [1.0, 0.0, 1.0]
    assert bundle["covariates"].shape == (3, 1)
    assert bundle["pc_covariates"].shape == (3, 2)
    assert meta["phenotype_column"] == "Trait"
    assert meta["covariate_columns"] == ["GC"]
    assert provenance["extra"]["stage"] == "prepare_data"


@pytest.mark.parametrize("pc_k,fail_eigh", [(0, False), (1, True)])
def test_prepare_data_main_omits_pc_covariates_when_disabled_or_eigh_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pc_k: int,
    fail_eigh: bool,
):
    species = tmp_path / "species.txt"
    species.write_text("A\nB\n")
    cov = tmp_path / "cov.txt"
    cov.write_text("1 0\n0 1\n")
    phenotype = tmp_path / "traits.tsv"
    phenotype.write_text("Species\tTrait\nA\t0\nB\t1\n")
    out_prefix = tmp_path / f"prep_pc_{pc_k}_{fail_eigh}"

    def fake_prepare_trait_inputs(*args, **kwargs):
        return {
            "species_list": ["A", "B"],
            "phylo_cov": np.eye(2),
            "phenotype": np.array([0.0, 1.0]),
            "busco": None,
            "covariates": None,
            "bridge_weights": np.ones(2),
            "covariate_names": [],
        }

    class MinimalLambdaResult:
        success = False

    monkeypatch.setattr(prepare_data, "prepare_trait_inputs", fake_prepare_trait_inputs)
    monkeypatch.setattr(
        prepare_data,
        "estimate_pagels_lambda",
        lambda phenotype, phylo_cov: (0.0, MinimalLambdaResult()),
    )
    monkeypatch.setattr(prepare_data, "calculate_neff_from_cov", lambda cov: 2.0)
    if fail_eigh:
        monkeypatch.setattr(
            prepare_data.np.linalg,
            "eigh",
            lambda cov: (_ for _ in ()).throw(np.linalg.LinAlgError("boom")),
        )

    args = build_prepare_parser().parse_args(
        [
            "--species-list",
            str(species),
            "--cov-matrix",
            str(cov),
            "--phenotype-file",
            str(phenotype),
            "--phenotype-column",
            "Trait",
            "--pc-k",
            str(pc_k),
            "--out-prefix",
            str(out_prefix),
        ]
    )

    if fail_eigh:
        with pytest.warns(RuntimeWarning, match="Trait.*1.*eigh.*boom"):
            prepare_data.main(args)
    else:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            prepare_data.main(args)

    bundle = np.load(str(out_prefix) + ".npz")
    meta = json.loads((tmp_path / f"prep_pc_{pc_k}_{fail_eigh}_meta.json").read_text())
    assert bundle["pc_covariates"].shape == (2, 0)
    assert meta["lambda_opt"] is None
    assert meta["lambda_success"] is False


def test_prepare_data_sparse_pc_failure_and_unexpected_error(monkeypatch):
    from argparse import Namespace
    from scipy.sparse.linalg import ArpackError

    args = Namespace(pc_k=2, large_n_mode=True, phenotype_column="trait")
    prep = {"phylo_cov": np.eye(4)}
    for error in (ArpackError(-1), RuntimeError("unexpected")):
        def fail(*args):
            raise error

        monkeypatch.setattr(prepare_data, "_large_n_pc_covariates", fail)
        if isinstance(error, ArpackError):
            with pytest.warns(RuntimeWarning, match="trait.*2.*eigsh"):
                assert prepare_data._optional_pc_covariates(prep, args) is None
        else:
            with pytest.raises(RuntimeError, match="unexpected"):
                prepare_data._optional_pc_covariates(prep, args)


@pytest.mark.parametrize("contents", ["", 'id,priority\n"unterminated', "id\nOG1\n"])
def test_candidate_reader_reports_invalid_summary_path(tmp_path, contents):
    path = tmp_path / "candidates.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match="candidates.csv"):
        _read_optional_csv(str(path))
    path.write_text("id,priority\n")
    assert _read_optional_csv(str(path)).empty
