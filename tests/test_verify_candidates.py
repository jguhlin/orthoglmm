import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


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
    assert df.loc[(df["orthogroup_id"] == "OG2") & (df["Species"] == "B"), "copy_number"].iloc[0] == 3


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
