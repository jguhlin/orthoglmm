import importlib
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest


vc = importlib.import_module("scripts.verify_candidates")


@dataclass(frozen=True)
class _TemporalConcordanceCase:
    trait_map: dict[str, int]
    gene_map: dict[str, int]
    targets: list[str]
    expected_score: float
    expected_class: str


def _assert_og_lookup_values(presence_lookup, copy_lookup) -> None:
    assert presence_lookup["OG1"].loc["A"] == 1
    assert presence_lookup["OG1"].loc["B"] == 0
    assert copy_lookup["OG2"].loc["A"] == 1


def _assert_temporal_concordance(
    *,
    tree: Path,
    case: _TemporalConcordanceCase,
) -> None:
    score, temporal_class = vc.evaluate_temporal_concordance(
        str(tree), case.trait_map, case.gene_map, case.targets
    )
    if np.isnan(case.expected_score):
        assert np.isnan(score)
    else:
        assert score == case.expected_score
    assert temporal_class == case.expected_class


def test_load_trait_binary_and_missing(tmp_path: Path):
    pheno = tmp_path / "pheno.tsv"
    pheno.write_text("""Species\tTrait\nA\tyes\nB\tno\nC\tNA\n""", encoding="utf-8")

    sr = vc.load_trait(str(pheno), value_col="Trait")
    assert sr.loc["A"] == 1.0
    assert sr.loc["B"] == 0.0
    assert np.isnan(sr.loc["C"])  # missing should map to NaN

    numeric_pheno = tmp_path / "numeric.tsv"
    numeric_pheno.write_text(
        "Species\tTrait\nA\t0.75\nB\tmaybe\n",
        encoding="utf-8",
    )
    numeric = vc.load_trait(str(numeric_pheno), value_col="Trait")
    assert numeric.loc["A"] == 0.75
    assert np.isnan(numeric.loc["B"])

    with pytest.raises(ValueError, match="Phenotype file must contain"):
        vc.load_trait(str(pheno), value_col="missing")


def test_load_genotypes_wide_to_long(tmp_path: Path):
    geno = tmp_path / "geno.tsv"
    geno.write_text("""Species\tOG1\tOG2\nA\t1\t0\nB\t2\t3\n""", encoding="utf-8")

    df = vc.load_genotypes(str(geno))
    # two OGs * two species = 4 records
    assert len(df) == 4
    # presence is derived from value>0
    assert set(df["presence"]) == {0, 1}
    # copy_number mirrors value
    assert (
        df.loc[
            (df["orthogroup_id"] == "OG2") & (df["Species"] == "B"), "copy_number"
        ].iloc[0]
        == 3
    )


def test_load_genotypes_long_defaults_and_lookup_builder(tmp_path: Path):
    geno = tmp_path / "geno.tsv"
    geno.write_text(
        "Species\torthogroup_id\tcopy_number\n"
        "A\tOG1\t2\n"
        "B\tOG1\t0\n"
        "A\tOG2\t1\n",
        encoding="utf-8",
    )

    df = vc.load_genotypes(str(geno))
    presence_lookup, copy_lookup = vc.build_lookup_from_genotypes(
        df,
        og_col="orthogroup_id",
        species_col="Species",
        presence_col="presence",
        copy_col="copy_number",
    )

    _assert_og_lookup_values(presence_lookup, copy_lookup)


def test_load_genotypes_long_defaults_presence_and_copy(tmp_path: Path):
    geno = tmp_path / "geno.tsv"
    geno.write_text(
        "Species\torthogroup_id\nA\tOG1\nB\tOG1\n",
        encoding="utf-8",
    )

    df = vc.load_genotypes(str(geno))

    assert df["presence"].tolist() == [1, 1]
    assert df["copy_number"].tolist() == [1, 1]

    presence_only = tmp_path / "presence_only.tsv"
    presence_only.write_text(
        "Species\torthogroup_id\tpresence\nA\tOG1\t1\nB\tOG1\t0\n",
        encoding="utf-8",
    )
    df = vc.load_genotypes(str(presence_only))
    assert df["copy_number"].tolist() == [1, 0]


def test_load_candidate_lookups_from_genotypes(tmp_path: Path):
    geno = tmp_path / "geno.tsv"
    geno.write_text(
        "Species\torthogroup_id\tcopy_number\n"
        "A\tOG1\t2\n"
        "B\tOG1\t0\n"
        "A\tOG2\t1\n",
        encoding="utf-8",
    )
    args = namedtuple(
        "Args",
        [
            "genotypes",
            "species_column",
            "og_column",
            "presence_column",
            "copy_column",
            "gene_tree_dir",
            "species_list",
        ],
    )(
        str(geno),
        "Species",
        "orthogroup_id",
        "presence",
        "copy_number",
        "unused",
        "unused",
    )
    hits = pd.DataFrame({"orthogroup_id": ["OG1", "OG2"]})

    presence_lookup, copy_lookup = vc.load_candidate_lookups(args, hits)

    _assert_og_lookup_values(presence_lookup, copy_lookup)


def test_build_lookup_from_gene_trees_handles_missing_and_bad_trees(
    tmp_path: Path, monkeypatch
):
    tree_dir = tmp_path / "trees"
    tree_dir.mkdir()
    species_list = tmp_path / "species.txt"
    species_list.write_text("A\nB\nC\n", encoding="utf-8")
    (tree_dir / "OG1_tree.txt").write_text("(A:1,B:1,C:1);", encoding="utf-8")
    (tree_dir / "OG_BAD_tree.txt").write_text("not a tree", encoding="utf-8")

    monkeypatch.setattr(
        vc,
        "generate_predictors_from_tree",
        lambda _tree, species: (
            np.array([1, 0, 1], dtype=int),
            np.array([2, 0, 1], dtype=int),
        ),
    )

    with pytest.warns(RuntimeWarning, match="Skipping gene tree for OG_BAD"):
        presence_lookup, copy_lookup = vc.build_lookup_from_gene_trees(
            ["OG1", "OG_BAD", "MISSING"],
            str(tree_dir),
            str(species_list),
            "presence",
            "copy_number",
        )

    assert sorted(presence_lookup) == ["OG1"]
    assert presence_lookup["OG1"].tolist() == [1, 0, 1]
    assert presence_lookup["OG1"].index.tolist() == ["A", "B", "C"]
    assert copy_lookup["OG1"].tolist() == [2, 0, 1]


def test_load_candidate_lookups_from_gene_trees(monkeypatch):
    args = namedtuple(
        "Args",
        [
            "genotypes",
            "species_column",
            "og_column",
            "presence_column",
            "copy_column",
            "gene_tree_dir",
            "species_list",
        ],
    )(
        None,
        "Species",
        "orthogroup_id",
        "presence",
        "copy_number",
        "trees",
        "species.txt",
    )
    hits = pd.DataFrame({"orthogroup_id": ["OG1", "OG2", "OG1"]})
    captured = {}

    def fake_build_lookup(og_ids, gene_tree_dir, species_list, presence_col, copy_col):
        captured["og_ids"] = list(og_ids)
        captured["gene_tree_dir"] = gene_tree_dir
        captured["species_list"] = species_list
        captured["presence_col"] = presence_col
        captured["copy_col"] = copy_col
        return {"OG1": pd.Series([1])}, {"OG1": pd.Series([2])}

    monkeypatch.setattr(vc, "build_lookup_from_gene_trees", fake_build_lookup)

    presence_lookup, copy_lookup = vc.load_candidate_lookups(args, hits)

    assert captured == {
        "og_ids": ["OG1", "OG2"],
        "gene_tree_dir": "trees",
        "species_list": "species.txt",
        "presence_col": "presence",
        "copy_col": "copy_number",
    }
    assert presence_lookup["OG1"].iloc[0] == 1
    assert copy_lookup["OG1"].iloc[0] == 2


def test_load_genotypes_rejects_unusable_shape(tmp_path: Path):
    geno = tmp_path / "bad.tsv"
    geno.write_text("A\tB\n1\t2\n", encoding="utf-8")

    try:
        vc.load_genotypes(str(geno))
    except ValueError as exc:
        assert "either a orthogroup_id column" in str(exc)
    else:
        raise AssertionError(
            "expected ValueError for genotype table without identifiers"
        )


def test_specificity_and_dosage_helpers():
    trait = np.array([1, 0, 0, 0], dtype=float)
    gene = np.array([1, 0, 0, 1], dtype=float)

    spec = vc.calculate_specificity(trait, gene)
    assert np.isclose(spec, 2 / 3)

    # enough high-CN positions to trigger the heuristic
    copy = np.array([1, 3, 4, 5, 6, 3, 4, 5, 6, 7], dtype=float)
    trait_long = np.array([1, 0, 0, 1, 0, 1, 0, 1, 0, 0], dtype=float)
    dosage = vc.calculate_dosage_z_score(copy, trait_long)
    assert np.isfinite(dosage)


def test_helper_edges_for_specificity_dosage_bridge_and_alignment():
    assert np.isnan(vc.calculate_specificity(None, np.array([1])))
    assert np.isnan(vc.calculate_specificity(np.array([1, 1]), np.array([1, 0])))
    assert np.isnan(
        vc.calculate_dosage_z_score(np.array([1, 2, 3]), np.array([0, 1, 0]))
    )
    assert np.isnan(
        vc.calculate_dosage_z_score(
            np.array([3, 4, 5, 6, 7], dtype=float),
            np.array([0, 1, 0, 1, 0], dtype=float),
        )
    )
    assert np.isnan(vc.calculate_bridge_impact(None, 1.0))
    assert np.isnan(vc.calculate_bridge_impact(np.inf, 1.0))
    assert vc.calculate_bridge_impact(3.0, -1.5) == 4.5

    trait = pd.Series([1.0], index=["A"])
    gene = pd.Series([1.0], index=["B"])
    t_vec, g_vec, common = vc._align_vectors(trait, gene)
    assert t_vec is None
    assert g_vec is None
    assert common == []


def test_extract_calibrator_for_mode_handles_map():
    calib = {
        "mode_calibrators": {
            "presence_absence": {"z": [0.0, 1.0], "p": [0.5, 0.01]},
            "copy_number": {"mode": "empirical", "z": [], "p": []},
        }
    }
    entry_presence = vc._extract_calibrator_for_mode(calib, "presence_absence")
    assert entry_presence["z"] == [0.0, 1.0]
    assert entry_presence["p"] == [0.5, 0.01]

    entry_copy = vc._extract_calibrator_for_mode(calib, "copy_number")
    assert entry_copy["mode"] == "empirical"
    assert entry_copy["z"] == []

    assert vc._extract_calibrator_for_mode(calib, "missing_mode") is None


def test_calibrator_and_target_branch_helpers(tmp_path: Path):
    assert vc.parse_target_branches(None) == []
    assert vc.parse_target_branches(" node1, ,node2 ") == ["node1", "node2"]
    assert vc.load_optional_calibrator(str(tmp_path / "missing.json")) is None

    calibrator = tmp_path / "calibrator.json"
    calibrator.write_text('{"presence": {"z": [0], "p": [1]}}')
    assert vc.load_optional_calibrator(str(calibrator)) == {
        "presence": {"z": [0], "p": [1]}
    }

    assert vc._extract_calibrator_for_mode(
        {"z": [1], "p": [0.5]}, "presence_absence"
    ) == {
        "z": [1],
        "p": [0.5],
    }
    assert vc._extract_calibrator_for_mode(
        {"calibrators": {"z": [2], "p": [0.2]}}, None
    ) == {
        "z": [2],
        "p": [0.2],
    }
    assert vc._extract_calibrator_for_mode(None, "presence_absence") is None

    assert np.isnan(vc.lambda_quantile_from_calibrator(1.0, {"calibrator": {}}, None))


def test_optional_ete_paths_warn_or_raise_when_dependency_missing(monkeypatch):
    monkeypatch.setattr(vc, "Tree", None)

    with pytest.raises(RuntimeError, match="ete3 is required"):
        vc._load_tree("tree.nwk")
    with pytest.warns(RuntimeWarning, match="ete3 not installed"):
        assert np.isnan(vc.count_convergence("tree.nwk", {}, {}))
    assert np.isnan(
        vc.calculate_loco_stability(
            "tree.nwk", pd.Series(dtype=float), pd.Series(dtype=float)
        )
    )


def test_load_dating_calibrations_json_and_csv(tmp_path: Path):
    json_path = tmp_path / "calibrations.json"
    json_path.write_text('{"ROOT": 12.5}', encoding="utf-8")
    assert vc.load_dating_calibrations(str(json_path)) == {"ROOT": 12.5}

    csv_path = tmp_path / "calibrations.csv"
    csv_path.write_text("node,age\nAB,4.0\nCD,8.0\n", encoding="utf-8")
    assert vc.load_dating_calibrations(str(csv_path)) == {"AB": 4.0, "CD": 8.0}

    assert vc.load_dating_calibrations(None) is None
    assert vc.load_dating_calibrations(str(tmp_path / "missing.csv")) is None


def test_calculate_dating_summary_success_and_warning(monkeypatch, tmp_path: Path):
    args = namedtuple("Args", ["calculate_dating", "calibrations"])(
        True, str(tmp_path / "missing.json")
    )
    monkeypatch.setattr(vc, "DATING_AVAILABLE", True)
    monkeypatch.setattr(
        vc, "calculate_node_ages", lambda *args, **kwargs: {"ROOT": 3.0}, raising=False
    )
    monkeypatch.setattr(
        vc,
        "find_trait_origin_node",
        lambda *args, **kwargs: ("ROOT", 3.0, {"A", "B"}),
        raising=False,
    )

    summary = vc.calculate_dating_summary(
        args, "tree.nwk", pd.Series([1.0, 1.0], index=["A", "B"])
    )

    assert summary["trait_origin_node"] == "ROOT"
    assert summary["trait_origin_age"] == 3.0
    assert summary["trait_origin_age_unit"] == "relative"
    assert summary["species_in_origin_clade"] == ["A", "B"]

    monkeypatch.setattr(
        vc,
        "calculate_node_ages",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bad tree")),
        raising=False,
    )
    with pytest.warns(UserWarning, match="Failed to calculate dating"):
        assert (
            vc.calculate_dating_summary(args, "tree.nwk", pd.Series(dtype=float)) == {}
        )

    args = namedtuple("Args", ["calculate_dating", "calibrations"])(False, None)
    assert vc.calculate_dating_summary(args, "tree.nwk", pd.Series(dtype=float)) == {}


def test_lambda_quantile_from_calibrator_uses_mode_specific_entry():
    calibrator = {
        "mode_calibrators": {
            "presence_absence": {"z": [0.0, 2.0], "p": [1.0, 0.1]},
            "copy_number": {"z": [0.0, 2.0], "p": [0.9, 0.2]},
        }
    }

    assert np.isclose(
        vc.lambda_quantile_from_calibrator(1.0, calibrator, "presence_absence"), 0.55
    )
    assert np.isclose(
        vc.lambda_quantile_from_calibrator(1.0, calibrator, "copy_number"), 0.55
    )
    assert np.isnan(vc.lambda_quantile_from_calibrator(1.0, None, "copy_number"))
    assert np.isnan(
        vc.lambda_quantile_from_calibrator(
            1.0,
            {"mode_calibrators": {"copy_number": {"z": [], "p": []}}},
            "copy_number",
        )
    )


def test_row_orthogroup_respects_custom_fallback_column():
    Row = namedtuple("Row", ["custom_og"])
    assert vc.row_orthogroup(Row("OGX"), "custom_og") == "OGX"


def test_calculate_candidate_metrics_uses_helpers(monkeypatch):
    calls = {}
    monkeypatch.setattr(
        vc,
        "count_convergence",
        lambda *args: calls.setdefault("count_convergence", 2),
    )
    monkeypatch.setattr(
        vc,
        "calculate_loco_stability",
        lambda *args: calls.setdefault("loco", 0.75),
    )
    monkeypatch.setattr(
        vc,
        "evaluate_temporal_concordance",
        lambda *args: calls.setdefault("temporal", (1.0, "Synchronous")),
    )
    Row = namedtuple("Row", ["z_score", "z_score_weighted", "z_score_unweighted"])
    row = Row(1.0, 3.0, -1.0)
    trait = pd.Series([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], index=list("ABCDEF"))
    gene_presence = pd.Series([1, 0, 1, 1, 0, 0], index=list("ABCDEF"))
    gene_copy = pd.Series([3, 3, 3, 3, 3, 1], index=list("ABCDEF"))
    calibrator = {"z": [0.0, 2.0], "p": [1.0, 0.0]}

    metrics = vc.calculate_candidate_metrics(
        row=row,
        og="OG1",
        test_mode="presence_absence",
        trait=trait,
        tree_path="unused.nwk",
        gene_presence=gene_presence,
        gene_copy=gene_copy,
        calibrator_obj=calibrator,
        target_branches=["node"],
    )

    assert metrics["n_independent_events"] == 2
    assert metrics["loco_stability"] == 0.75
    assert metrics["temporal_concordance"] == 1.0
    assert metrics["event_classification"] == "Synchronous"
    assert metrics["bridge_weight_impact"] == 4.0
    assert np.isclose(metrics["lambda_null_quantile"], 0.5)
    assert np.isfinite(metrics["specificity"])
    assert np.isfinite(metrics["dosage_z_score"])


def test_calculate_candidate_metrics_warns_on_bad_calibrator():
    Row = namedtuple("Row", ["z_score"])
    with pytest.warns(RuntimeWarning, match="Failed to apply calibrator for OG1"):
        metrics = vc.calculate_candidate_metrics(
            row=Row(1.0),
            og="OG1",
            test_mode="presence_absence",
            trait=pd.Series(dtype=float),
            tree_path="unused.nwk",
            gene_presence=None,
            gene_copy=None,
            calibrator_obj={"z": [0.0, 1.0], "p": [1.0]},
            target_branches=[],
        )

    assert np.isnan(metrics["lambda_null_quantile"])


def test_dynamic_modes_use_content_metrics_and_presence_dosage(monkeypatch):
    calls = {}
    monkeypatch.setattr(vc, "count_convergence", lambda *args: 3)
    monkeypatch.setattr(vc, "calculate_loco_stability", lambda *args: 0.8)
    monkeypatch.setattr(
        vc,
        "evaluate_temporal_concordance",
        lambda *args: calls.setdefault("temporal", (0.7, "Concordant")),
    )
    Row = namedtuple("Row", ["z_score"])
    trait = pd.Series([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], index=list("ABCDEF"))
    gene_presence = pd.Series([1, 0, 1, 1, 0, 0], index=list("ABCDEF"))
    gene_copy = pd.Series([3, 3, 3, 3, 3, 1], index=list("ABCDEF"))

    presence_metrics = vc.calculate_candidate_metrics(
        row=Row(1.0),
        og="DUP:OG1:1",
        test_mode="duplication_presence",
        trait=trait,
        tree_path="unused.nwk",
        gene_presence=gene_presence,
        gene_copy=gene_copy,
        calibrator_obj=None,
        target_branches=["node"],
    )
    count_metrics = vc.calculate_candidate_metrics(
        row=Row(1.0),
        og="XENOLOG_OG:OG1",
        test_mode="xenolog_count",
        trait=trait,
        tree_path="unused.nwk",
        gene_presence=gene_presence,
        gene_copy=gene_copy,
        calibrator_obj=None,
        target_branches=["node"],
    )

    assert presence_metrics["n_independent_events"] == 3
    assert presence_metrics["temporal_concordance"] == 0.7
    assert np.isfinite(presence_metrics["dosage_z_score"])
    assert count_metrics["n_independent_events"] == 3
    assert np.isnan(count_metrics["dosage_z_score"])


def test_verified_candidates_use_parent_orthogroup_for_feature_rows(monkeypatch):
    args = namedtuple("Args", ["og_column"])("orthogroup_id")
    hits = pd.DataFrame(
        {
            "orthogroup_id": ["DUP:OG1:1"],
            "parent_orthogroup_id": ["OG1"],
            "test_mode": ["duplication_presence"],
            "z_score": [3.0],
            "p_val_calibrated": [0.01],
        }
    )
    presence_lookup = {"OG1": pd.Series([1, 0], index=["A", "B"])}
    copy_lookup = {"OG1": pd.Series([2, 0], index=["A", "B"])}
    captured = {}

    def fake_metrics(**kwargs):
        captured.update(kwargs)
        return {
            "n_independent_events": 1,
            "specificity": 0.5,
            "bridge_weight_impact": np.nan,
            "loco_stability": 1.0,
            "lambda_null_quantile": np.nan,
            "dosage_z_score": 0.0,
            "temporal_concordance": np.nan,
            "event_classification": "NA",
        }

    monkeypatch.setattr(vc, "calculate_candidate_metrics", fake_metrics)
    out = vc.build_verified_candidates_df(
        hits=hits,
        args=args,
        trait=pd.Series([1.0, 0.0], index=["A", "B"]),
        tree_path="tree.nwk",
        presence_lookup=presence_lookup,
        copy_lookup=copy_lookup,
        calibrator_obj=None,
        target_branches=[],
        rf_rank_map={"OG1": 4},
        dating_data={},
    )

    assert captured["og"] == "DUP:OG1:1"
    assert captured["gene_presence"].equals(presence_lookup["OG1"])
    assert out.loc[0, "lookup_orthogroup_id"] == "OG1"
    assert out.loc[0, "rf_importance_rank"] == 4


def test_build_verified_candidates_df_ranks_and_adds_optional_metadata(monkeypatch):
    args = namedtuple("Args", ["og_column"])("orthogroup_id")
    hits = pd.DataFrame(
        {
            "orthogroup_id": ["OG2", "OG1"],
            "test_mode": ["copy_number", "presence_absence"],
            "z_score": [1.0, 5.0],
            "p_val_calibrated": [0.2, 0.01],
        }
    )
    presence_lookup = {
        "OG1": pd.Series([1, 0], index=["A", "B"]),
        "OG2": pd.Series([0, 1], index=["A", "B"]),
    }
    copy_lookup = {
        "OG1": pd.Series([1, 0], index=["A", "B"]),
        "OG2": pd.Series([0, 2], index=["A", "B"]),
    }

    def fake_metrics(**kwargs):
        return {
            "n_independent_events": 1 if kwargs["og"] == "OG1" else 0,
            "specificity": 0.5,
            "bridge_weight_impact": np.nan,
            "loco_stability": 1.0,
            "lambda_null_quantile": 0.25,
            "dosage_z_score": np.nan,
            "temporal_concordance": np.nan,
            "event_classification": "NA",
        }

    monkeypatch.setattr(vc, "calculate_candidate_metrics", fake_metrics)
    out = vc.build_verified_candidates_df(
        hits=hits,
        args=args,
        trait=pd.Series([1.0, 0.0], index=["A", "B"]),
        tree_path="tree.nwk",
        presence_lookup=presence_lookup,
        copy_lookup=copy_lookup,
        calibrator_obj=None,
        target_branches=[],
        rf_rank_map={"OG1": 2, "OG2": 1},
        dating_data={
            "trait_origin_node": "ROOT",
            "trait_origin_age": 4.0,
            "trait_origin_age_unit": "relative",
            "species_in_origin_clade": ["A", "B"],
        },
    )

    assert out["orthogroup_id"].tolist() == ["OG1", "OG2"]
    assert out["rank"].tolist() == [1, 2]
    assert out["rf_importance_rank"].tolist() == [2, 1]
    assert out["trait_origin_node"].tolist() == ["ROOT", "ROOT"]
    assert out["species_in_origin_clade"].tolist() == ["A,B", "A,B"]
    assert out["module_id"].tolist() == [1, 2]


def test_build_verified_candidates_df_warns_when_modules_fail(monkeypatch):
    args = namedtuple("Args", ["og_column"])("orthogroup_id")
    hits = pd.DataFrame({"orthogroup_id": ["OG1"], "z_score": [1.0]})
    monkeypatch.setattr(
        vc,
        "calculate_candidate_metrics",
        lambda **kwargs: {
            "n_independent_events": np.nan,
            "specificity": np.nan,
            "bridge_weight_impact": np.nan,
            "loco_stability": np.nan,
            "lambda_null_quantile": np.nan,
            "dosage_z_score": np.nan,
            "temporal_concordance": np.nan,
            "event_classification": "NA",
        },
    )
    monkeypatch.setattr(
        vc,
        "assign_modules",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no modules")),
    )

    with pytest.warns(RuntimeWarning, match="Failed to assign candidate modules"):
        out = vc.build_verified_candidates_df(
            hits=hits,
            args=args,
            trait=pd.Series(dtype=float),
            tree_path="tree.nwk",
            presence_lookup={},
            copy_lookup={},
            calibrator_obj=None,
            target_branches=[],
            rf_rank_map=None,
            dating_data={},
        )

    assert np.isnan(out["module_id"].iloc[0])


def test_prepare_and_write_verified_candidates_orchestration(
    tmp_path: Path, monkeypatch, capsys
):
    hits_path = tmp_path / "hits.csv"
    hits_path.write_text(
        "orthogroup_id,test_mode,z_score,p_val_calibrated\n"
        "OG1,presence_absence,3.0,0.01\n",
        encoding="utf-8",
    )
    args = namedtuple(
        "Args",
        [
            "top_hits",
            "tree",
            "phenotype",
            "phenotype_column",
            "species_column",
            "og_column",
            "calibrator",
            "target_branches",
            "out",
        ],
    )(
        str(hits_path),
        "tree.nwk",
        "phenotypes.csv",
        "trait",
        "Species",
        "orthogroup_id",
        "calibrator.json",
        "node_a,node_b",
        str(tmp_path / "nested" / "verified.csv"),
    )
    trait = pd.Series([1.0, 0.0], index=["A", "B"])
    presence_lookup = {"OG1": pd.Series([1, 0], index=["A", "B"])}
    copy_lookup = {"OG1": pd.Series([1, 0], index=["A", "B"])}
    calibrator = {"z": [0.0, 3.0], "p": [1.0, 0.01]}
    captured = {}

    monkeypatch.setattr(vc, "load_trait", lambda *a, **k: trait)
    monkeypatch.setattr(
        vc, "load_candidate_lookups", lambda *a, **k: (presence_lookup, copy_lookup)
    )
    monkeypatch.setattr(vc, "load_optional_calibrator", lambda path: calibrator)
    monkeypatch.setattr(vc, "compute_rf_importance", lambda *a, **k: {"OG1": 1})
    monkeypatch.setattr(
        vc,
        "calculate_dating_summary",
        lambda *a, **k: {"trait_origin_node": "ROOT"},
    )

    def fake_build_verified_candidates_df(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"orthogroup_id": ["OG1"], "rank": [1]})

    monkeypatch.setattr(
        vc, "build_verified_candidates_df", fake_build_verified_candidates_df
    )

    out_df = vc.prepare_verified_candidates(args)
    assert out_df["orthogroup_id"].tolist() == ["OG1"]
    assert captured["trait"].equals(trait)
    assert captured["presence_lookup"] == presence_lookup
    assert captured["copy_lookup"] == copy_lookup
    assert captured["calibrator_obj"] == calibrator
    assert captured["target_branches"] == ["node_a", "node_b"]
    assert captured["rf_rank_map"] == {"OG1": 1}
    assert captured["dating_data"] == {"trait_origin_node": "ROOT"}

    written = vc.write_verified_candidates(out_df, args.out)
    assert written == tmp_path / "nested" / "verified.csv"
    assert pd.read_csv(written)["orthogroup_id"].tolist() == ["OG1"]

    monkeypatch.setattr(vc, "prepare_verified_candidates", lambda parsed_args: out_df)
    vc.main(args)
    assert "wrote 1 rows" in capsys.readouterr().out


def test_rank_verified_candidates_breaks_calibrated_p_ties_by_abs_z():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["LOW", "HIGH", "MID"],
            "p_val_calibrated": [1e-4, 1e-4, 1e-3],
            "z_score": [2.0, -9.0, 5.0],
        }
    )

    out = vc.rank_verified_candidates(df)

    assert out["orthogroup_id"].tolist() == ["HIGH", "LOW", "MID"]


def test_rank_verified_candidates_falls_back_to_abs_z_and_modules():
    df = pd.DataFrame({"orthogroup_id": ["A", "B"], "z_score": [-1.0, 3.0]})
    out = vc.rank_verified_candidates(df)
    assert out["orthogroup_id"].tolist() == ["B", "A"]

    top_hits = pd.DataFrame({"orthogroup_id": ["OG1", "OG2", "OG3"]})
    presence_lookup = {
        "OG1": pd.Series([1, 0], index=["A", "B"]),
        "OG2": pd.Series([1, 0], index=["A", "B"]),
        "OG3": pd.Series([0, 1], index=["A", "B"]),
    }
    modules = vc.assign_modules(top_hits, presence_lookup)
    assert modules.tolist() == [1, 1, 2]


def test_temporal_concordance_classes(tmp_path: Path):
    tree = tmp_path / "tree.nwk"
    tree.write_text("((A:1,B:1)AB:1,C:1)ROOT;")
    trait_map = {"A": 1, "B": 1, "C": 0}

    cases = [
        _TemporalConcordanceCase(
            trait_map=trait_map,
            gene_map={"A": 1, "B": 1, "C": 0},
            targets=[],
            expected_score=float("nan"),
            expected_class="NA",
        ),
        _TemporalConcordanceCase(
            trait_map=trait_map,
            gene_map={"A": 1, "B": 1, "C": 0},
            targets=["AB"],
            expected_score=1.0,
            expected_class="Synchronous",
        ),
        _TemporalConcordanceCase(
            trait_map=trait_map,
            gene_map={"A": 1, "B": 0, "C": 0},
            targets=["AB"],
            expected_score=0.5,
            expected_class="Consolidation",
        ),
        _TemporalConcordanceCase(
            trait_map={"A": 1, "B": 0, "C": 0},
            gene_map={"A": 1, "B": 1, "C": 0},
            targets=["A"],
            expected_score=0.75,
            expected_class="Pre-adaptation",
        ),
        _TemporalConcordanceCase(
            trait_map=trait_map,
            gene_map={"A": 0, "B": 0, "C": 1},
            targets=["AB"],
            expected_score=float("nan"),
            expected_class="Clade-Linked",
        ),
        _TemporalConcordanceCase(
            trait_map=trait_map,
            gene_map={"A": 0, "B": 0, "C": 0},
            targets=["MISSING"],
            expected_score=float("nan"),
            expected_class="Clade-Linked",
        ),
    ]
    for case in cases:
        _assert_temporal_concordance(tree=tree, case=case)


def test_compute_rf_importance_edges_and_success(monkeypatch):
    trait = pd.Series([1, 0, 1, 0, 1], index=list("ABCDE"))
    presence_lookup = {
        "OG1": pd.Series([1, 0, 1, 0, 1], index=list("ABCDE")),
        "OG2": pd.Series([0, 1, 0, 1, 0], index=list("ABCDE")),
    }

    assert (
        vc.compute_rf_importance(pd.Series(dtype=float), presence_lookup, ["OG1"])
        is None
    )
    assert vc.compute_rf_importance(trait, {}, ["OG1"]) is None
    assert (
        vc.compute_rf_importance(trait.iloc[:4], presence_lookup, ["OG1", "OG2"])
        is None
    )

    class FakeBooster:
        def get_score(self, importance_type):
            assert importance_type == "gain"
            return {"f0": 1.0, "f1": 10.0}

    class FakeXGBClassifier:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y):
            self.X_shape = X.shape
            self.y = y
            return self

        def get_booster(self):
            return FakeBooster()

    fake_module = types.SimpleNamespace(XGBClassifier=FakeXGBClassifier)
    monkeypatch.setitem(sys.modules, "xgboost", fake_module)

    assert vc.compute_rf_importance(trait, presence_lookup, ["OG1", "OG2"]) == {
        "OG2": 1,
        "OG1": 2,
    }


def test_build_parser_accepts_verification_options():
    args = vc.build_parser().parse_args(
        [
            "--top-hits",
            "hits.csv",
            "--tree",
            "species.nwk",
            "--phenotype",
            "phenotypes.tsv",
            "--phenotype-column",
            "trait",
            "--genotypes",
            "genotypes.tsv",
            "--target-branches",
            "node1,node2",
            "--calculate-dating",
            "--calibrations",
            "cal.csv",
            "--out",
            "verified.csv",
        ]
    )

    assert args.top_hits == "hits.csv"
    assert args.genotypes == "genotypes.tsv"
    assert args.target_branches == "node1,node2"
    assert args.calculate_dating is True
    assert args.calibrations == "cal.csv"
    assert args.out == "verified.csv"
