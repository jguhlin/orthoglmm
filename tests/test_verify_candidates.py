import importlib.util
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


_MOD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_candidates.py"
_SPEC = importlib.util.spec_from_file_location("verify_candidates", str(_MOD_PATH))
assert _SPEC is not None and _SPEC.loader is not None
vc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vc)


def test_load_trait_binary_and_missing(tmp_path: Path):
    pheno = tmp_path / "pheno.tsv"
    pheno.write_text("""Species\tTrait\nA\tyes\nB\tno\nC\tNA\n""", encoding="utf-8")

    sr = vc.load_trait(str(pheno), value_col="Trait")
    assert sr.loc["A"] == 1.0
    assert sr.loc["B"] == 0.0
    assert np.isnan(sr.loc["C"])  # missing should map to NaN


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

    assert presence_lookup["OG1"].loc["A"] == 1
    assert presence_lookup["OG1"].loc["B"] == 0
    assert copy_lookup["OG2"].loc["A"] == 1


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

    sync_score, sync_class = vc.evaluate_temporal_concordance(
        str(tree), trait_map, {"A": 1, "B": 1, "C": 0}, ["AB"]
    )
    assert sync_score == 1.0
    assert sync_class == "Synchronous"

    cons_score, cons_class = vc.evaluate_temporal_concordance(
        str(tree), trait_map, {"A": 1, "B": 0, "C": 0}, ["AB"]
    )
    assert cons_score == 0.5
    assert cons_class == "Consolidation"

    missing_score, missing_class = vc.evaluate_temporal_concordance(
        str(tree), trait_map, {"A": 0, "B": 0, "C": 0}, ["MISSING"]
    )
    assert np.isnan(missing_score)
    assert missing_class == "Clade-Linked"
