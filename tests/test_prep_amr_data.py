"""Tests for AMR preparation helpers."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import pandas as pd
import pytest

prep_amr = pytest.importorskip("scripts.prep_amr_data")


def test_sanitize_id_is_stable_ascii_and_unique() -> None:
    seen: defaultdict[str, int] = defaultdict(int)

    assert prep_amr.sanitize_id("gene-A (beta)", seen) == "gene_A_beta"
    assert prep_amr.sanitize_id("gene-A (beta)", seen) == "gene_A_beta_1"
    assert prep_amr.sanitize_id("!!!", seen) == "OG"


def test_write_dummy_tree_skips_singletons_and_writes_star_tree(tmp_path: Path) -> None:
    singleton = tmp_path / "singleton.nwk"
    prep_amr.write_dummy_tree(["A"], 0.5, singleton)
    assert not singleton.exists()

    tree_path = tmp_path / "gene.nwk"
    prep_amr.write_dummy_tree(["A", "B"], 0.25, tree_path)
    assert tree_path.read_text(encoding="utf-8") == "(A:0.250000,B:0.250000);\n"


def test_load_common_samples_prunes_to_shared_isolates(tmp_path: Path) -> None:
    tree_path = tmp_path / "core.nwk"
    leaves = ",".join(f"S{i}:1" for i in range(12))
    tree_path.write_text(f"({leaves});\n", encoding="utf-8")
    phenotype = pd.DataFrame({"sample": [f"S{i}" for i in range(1, 13)]})
    matrix_samples = [f"S{i}" for i in range(0, 11)]

    tree, ordered = prep_amr.load_common_samples(
        tree_path,
        phenotype,
        "sample",
        matrix_samples,
    )

    assert ordered == [f"S{i}" for i in range(1, 11)]
    assert [leaf.taxon.label for leaf in tree.leaf_node_iter()] == ordered


def test_load_common_samples_rejects_too_few_shared_isolates(tmp_path: Path) -> None:
    tree_path = tmp_path / "core.nwk"
    tree_path.write_text("(A:1,B:1,C:1);\n", encoding="utf-8")
    phenotype = pd.DataFrame({"sample": ["A", "B", "C"]})

    with pytest.raises(ValueError, match="Only 3 shared isolates"):
        prep_amr.load_common_samples(tree_path, phenotype, "sample", ["A", "B", "C"])


def test_parse_args_accepts_required_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "prep_amr_data.py",
            "--gene-matrix",
            "matrix.tsv",
            "--phenotype-file",
            "phenotypes.tsv",
            "--species-tree",
            "tree.nwk",
            "--phenotype-columns",
            "drug_a",
            "drug_b",
        ],
    )

    args = prep_amr.parse_args()
    assert args.gene_matrix == "matrix.tsv"
    assert args.phenotype_file == "phenotypes.tsv"
    assert args.species_tree == "tree.nwk"
    assert args.phenotype_columns == ["drug_a", "drug_b"]


def test_main_prepares_synthetic_amr_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    samples = [f"S{i}" for i in range(12)]
    tree_path = tmp_path / "core.nwk"
    tree_path.write_text(
        "(" + ",".join(f"{sample}:1" for sample in samples) + ");\n",
        encoding="utf-8",
    )
    phenotype_path = tmp_path / "phenotypes.tsv"
    pd.DataFrame(
        {
            "samples": samples,
            "penicillin": [0, 1] * 6,
            "erythromycin": [1, 0] * 6,
        }
    ).to_csv(phenotype_path, sep="\t", index=False)
    matrix_path = tmp_path / "gene_presence_absence.Rtab"
    matrix_path.write_text(
        "\n".join(
            [
                "\t".join(["Gene", *samples]),
                "\t".join(["gene-A", *["1"] * 6, *["0"] * 6]),
                "\t".join(["gene-A", *["1"] * 7, *["0"] * 5]),
                "\t".join(["too-rare", "1", *["0"] * 11]),
                "\t".join(["too-common", *["1"] * 12]),
                "\t".join(["bad-values", "x", "1", "1", "1", "1", "1", *["0"] * 6]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "prepared"

    def fake_create_relatedness_matrix(tree_input, cov_output, species_output):
        Path(cov_output).write_text("1 0\n0 1\n", encoding="utf-8")
        Path(species_output).write_text("\n".join(samples) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        prep_amr,
        "create_relatedness_matrix",
        fake_create_relatedness_matrix,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "prep_amr_data.py",
            "--gene-matrix",
            str(matrix_path),
            "--phenotype-file",
            str(phenotype_path),
            "--species-tree",
            str(tree_path),
            "--phenotype-columns",
            "penicillin",
            "erythromycin",
            "--output-dir",
            str(out_dir),
            "--min-carriers",
            "2",
            "--max-frequency",
            "0.99",
            "--branch-length",
            "0.5",
        ],
    )

    prep_amr.main()

    manifest = pd.read_csv(out_dir / "gene_manifest.csv")
    assert manifest["orthogroup_id"].tolist() == ["gene_A", "gene_A_1", "bad_values"]
    assert manifest["carriers"].tolist() == [6, 7, 5]
    assert (
        (out_dir / "gene_trees" / "gene_A_tree.txt")
        .read_text(encoding="utf-8")
        .startswith("(S0:0.500000")
    )
    pheno = pd.read_csv(out_dir / "phenotypes.csv")
    assert pheno["Species"].tolist() == samples
    meta = json.loads((out_dir / "prep_meta.json").read_text(encoding="utf-8"))
    assert meta["n_species"] == 12
    assert meta["n_gene_trees"] == 3
    assert meta["max_carriers"] is None
    assert meta["phenotype_columns"] == ["penicillin", "erythromycin"]
    assert "--- AMR prep complete ---" in capsys.readouterr().out


def test_main_overwrites_existing_output_and_skips_empty_and_max_carrier_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [f"S{i}" for i in range(10)]
    tree_path = tmp_path / "core.nwk"
    tree_path.write_text(
        "(" + ",".join(f"{sample}:1" for sample in samples) + ");\n",
        encoding="utf-8",
    )
    phenotype_path = tmp_path / "phenotypes.tsv"
    pd.DataFrame({"samples": samples, "drug": [0, 1] * 5}).to_csv(
        phenotype_path,
        sep="\t",
        index=False,
    )
    matrix_path = tmp_path / "matrix.tsv"
    matrix_path.write_text(
        "\n".join(
            [
                "\t".join(["Gene", *samples]),
                "",
                "\t".join(["too-many", *["1"] * 10]),
                "\t".join(["kept", *["1"] * 3, *["0"] * 7]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "prepared"
    out_dir.mkdir()
    stale = out_dir / "stale.txt"
    stale.write_text("remove me", encoding="utf-8")

    def fake_create_relatedness_matrix(tree_input, cov_output, species_output):
        Path(cov_output).write_text("1 0\n0 1\n", encoding="utf-8")
        Path(species_output).write_text("\n".join(samples) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        prep_amr,
        "create_relatedness_matrix",
        fake_create_relatedness_matrix,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "prep_amr_data.py",
            "--gene-matrix",
            str(matrix_path),
            "--phenotype-file",
            str(phenotype_path),
            "--species-tree",
            str(tree_path),
            "--phenotype-columns",
            "drug",
            "--output-dir",
            str(out_dir),
            "--min-carriers",
            "2",
            "--max-carriers",
            "9",
            "--overwrite",
        ],
    )

    prep_amr.main()

    manifest = pd.read_csv(out_dir / "gene_manifest.csv")
    assert manifest["orthogroup_id"].tolist() == ["kept"]
    assert manifest["carriers"].tolist() == [3]
    assert not stale.exists()


def test_main_validates_required_phenotype_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree_path = tmp_path / "core.nwk"
    tree_path.write_text("(A:1,B:1);\n", encoding="utf-8")
    phenotype_path = tmp_path / "phenotypes.tsv"
    phenotype_path.write_text("samples\ttrait\nA\t1\nB\t0\n", encoding="utf-8")
    matrix_path = tmp_path / "matrix.tsv"
    matrix_path.write_text("Gene\tA\tB\ngene\t1\t0\n", encoding="utf-8")

    base = [
        "prep_amr_data.py",
        "--gene-matrix",
        str(matrix_path),
        "--phenotype-file",
        str(phenotype_path),
        "--species-tree",
        str(tree_path),
    ]
    monkeypatch.setattr("sys.argv", [*base, "--sample-column", "missing"])
    with pytest.raises(ValueError, match="Sample column 'missing'"):
        prep_amr.main()

    monkeypatch.setattr(
        "sys.argv",
        [*base, "--phenotype-columns", "missing_trait"],
    )
    with pytest.raises(ValueError, match="Phenotype column 'missing_trait'"):
        prep_amr.main()
