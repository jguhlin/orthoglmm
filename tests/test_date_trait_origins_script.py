"""Tests for the trait-origin dating CLI helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from orthoglmm.dating import DatingResult
from scripts import date_trait_origins as dto


def _result() -> DatingResult:
    return DatingResult(
        origin_node="node_A",
        origin_age=12.5,
        origin_age_unit="MYA",
        species_in_clade={"sp_b", "sp_a"},
        n_species_with_trait=2,
        n_species_total=4,
        ancestral_states={
            "node_A": {"state": [0, 1]},
            "sp_a": {"state": 1, "certainty": 0.8},
        },
        calibration_info={"n_calibrations": 2, "r_squared": 0.99},
    )


def _minimal_result() -> DatingResult:
    return DatingResult(
        origin_node="root",
        origin_age=0.0,
        origin_age_unit="relative",
        species_in_clade=set(),
        n_species_with_trait=0,
        n_species_total=2,
        ancestral_states={"root": {"state": 0}},
        calibration_info={},
    )


def test_load_trait_mapping_uses_second_column_by_default(tmp_path: Path) -> None:
    trait_path = tmp_path / "traits.tsv"
    trait_path.write_text("species\ttrait\tignored\nsp_a\t1\tx\nsp_b\t0\ty\n")

    assert dto.load_trait_mapping(str(trait_path)) == {"sp_a": 1, "sp_b": 0}


def test_load_trait_mapping_respects_explicit_trait_column(tmp_path: Path) -> None:
    trait_path = tmp_path / "traits.csv"
    trait_path.write_text("species,trait_a,trait_b\nsp_a,0,1\nsp_b,1,0\n")

    assert dto.load_trait_mapping(str(trait_path), "trait_b") == {
        "sp_a": 1,
        "sp_b": 0,
    }


def test_load_trait_mapping_rejects_bad_inputs(tmp_path: Path) -> None:
    one_column = tmp_path / "bad.csv"
    one_column.write_text("species\nsp_a\n")
    valid = tmp_path / "valid.csv"
    valid.write_text("species,trait\nsp_a,1\n")

    with pytest.raises(FileNotFoundError, match="Trait file not found"):
        dto.load_trait_mapping(str(tmp_path / "missing.csv"))
    with pytest.raises(ValueError, match="at least 2 columns"):
        dto.load_trait_mapping(str(one_column))
    with pytest.raises(ValueError, match="Trait column 'missing' not found"):
        dto.load_trait_mapping(str(valid), "missing")


def test_load_calibrations_from_json_and_table(tmp_path: Path) -> None:
    json_path = tmp_path / "calibrations.json"
    json_path.write_text(json.dumps({"root": 100.0, "node_A": 50.0}))
    table_path = tmp_path / "calibrations.tsv"
    table_path.write_text("node\tage\nroot\t100\nnode_A\t50\n")

    assert dto.load_calibrations(str(json_path)) == {"root": 100.0, "node_A": 50.0}
    assert dto.load_calibrations(str(table_path)) == {"root": 100.0, "node_A": 50.0}


def test_load_calibrations_rejects_bad_inputs(tmp_path: Path) -> None:
    one_column = tmp_path / "bad.csv"
    one_column.write_text("node\nroot\n")

    with pytest.raises(FileNotFoundError, match="Calibration file not found"):
        dto.load_calibrations(str(tmp_path / "missing.csv"))
    with pytest.raises(ValueError, match="at least 2 columns"):
        dto.load_calibrations(str(one_column))


def test_trait_species_count_uses_binary_threshold() -> None:
    assert dto.trait_species_count({"a": "1", "b": 0.5, "c": 0.51}) == (2, 3)
    assert dto.trait_species_count({"a": 0.2, "b": 0.3}, threshold=0.25) == (1, 2)


def test_dating_result_payload_is_stable_and_sorted() -> None:
    payload = dto.dating_result_payload(_result())

    assert payload == {
        "origin_node": "node_A",
        "origin_age": 12.5,
        "origin_age_unit": "MYA",
        "n_species_with_trait": 2,
        "n_species_total": 4,
        "species_in_clade": ["sp_a", "sp_b"],
        "calibration_info": {"n_calibrations": 2, "r_squared": 0.99},
    }


def test_ancestral_state_rows_formats_ambiguous_states() -> None:
    rows = dto.ancestral_state_rows(_result())

    assert rows == [
        {"node": "node_A", "state": "0,1", "certainty": 0.0},
        {"node": "sp_a", "state": "1", "certainty": 0.8},
    ]


def test_format_optional_float_handles_missing_metadata() -> None:
    assert dto._format_optional_float(1.23456, digits=2) == "1.23"
    assert dto._format_optional_float(None, digits=2) == "N/A"
    assert dto._format_optional_float("missing", digits=2) == "N/A"


def test_write_dating_outputs_writes_json_and_optional_ancestral_csv(
    tmp_path: Path,
) -> None:
    written = dto.write_dating_outputs(
        _result(),
        tmp_path / "nested" / "trait_origin.txt",
        save_ancestral=True,
    )

    assert set(written) == {"json", "ancestral"}
    assert written["json"] == tmp_path / "nested" / "trait_origin.json"
    assert written["ancestral"] == tmp_path / "nested" / "trait_origin_ancestral.csv"
    assert json.loads(written["json"].read_text())["species_in_clade"] == [
        "sp_a",
        "sp_b",
    ]
    ancestral = pd.read_csv(written["ancestral"])
    assert ancestral.to_dict(orient="records") == [
        {"node": "node_A", "state": "0,1", "certainty": 0.0},
        {"node": "sp_a", "state": "1", "certainty": 0.8},
    ]

    minimal = dto.write_dating_outputs(
        _minimal_result(),
        tmp_path / "minimal.json",
        save_ancestral=False,
    )
    assert set(minimal) == {"json"}
    assert not (tmp_path / "minimal_ancestral.csv").exists()


def test_main_orchestrates_load_analyze_and_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trait_path = tmp_path / "traits.csv"
    trait_path.write_text("species,trait\nsp_a,1\nsp_b,0\n")
    cal_path = tmp_path / "calibrations.csv"
    cal_path.write_text("node,age\nroot,100\n")
    output_path = tmp_path / "dating.json"
    calls = []

    def fake_date_trait_origin(**kwargs: object) -> DatingResult:
        calls.append(kwargs)
        result = _result()
        result.ancestral_states["internal_scalar"] = {"state": 0.25}
        return result

    monkeypatch.setattr(dto, "date_trait_origin", fake_date_trait_origin)

    dto.main(
        argparse.Namespace(
            tree="tree.nwk",
            trait_file=str(trait_path),
            trait_column=None,
            calibrations=str(cal_path),
            method="fitch",
            output=str(output_path),
            save_ancestral=True,
            show_ancestral=True,
        )
    )

    assert calls == [
        {
            "tree_newick": "tree.nwk",
            "trait_map": {"sp_a": 1, "sp_b": 0},
            "calibration_dict": {"root": 100.0},
            "method": "fitch",
        }
    ]
    assert json.loads(output_path.read_text())["origin_node"] == "node_A"
    assert (tmp_path / "dating_ancestral.csv").exists()
    captured = capsys.readouterr().out
    assert "Species with trait: 1/2" in captured
    assert "Scaling: age = N/A * distance + N/A" in captured
    assert "node_A: [0,1]" in captured
    assert "internal_scalar: 0.25" in captured


def test_main_minimal_relative_run_omits_optional_sections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trait_path = tmp_path / "traits.tsv"
    trait_path.write_text("species\ttrait\nsp_a\t0\nsp_b\t0\n")
    output_path = tmp_path / "minimal.json"
    calls = []

    def fake_date_trait_origin(**kwargs: object) -> DatingResult:
        calls.append(kwargs)
        return _minimal_result()

    monkeypatch.setattr(dto, "date_trait_origin", fake_date_trait_origin)

    dto.main(
        argparse.Namespace(
            tree="tree.nwk",
            trait_file=str(trait_path),
            trait_column="trait",
            calibrations=None,
            method="ml",
            output=str(output_path),
            save_ancestral=False,
            show_ancestral=False,
        )
    )

    assert calls == [
        {
            "tree_newick": "tree.nwk",
            "trait_map": {"sp_a": 0, "sp_b": 0},
            "calibration_dict": None,
            "method": "ml",
        }
    ]
    assert json.loads(output_path.read_text())["origin_age_unit"] == "relative"
    assert not (tmp_path / "minimal_ancestral.csv").exists()
    out = capsys.readouterr().out
    assert "Age unit: relative" in out
    assert "Species in clade:" not in out
    assert "Calibration Information:" not in out
    assert "Ancestral States" not in out


def test_build_parser_accepts_minimal_required_arguments() -> None:
    args = dto.build_parser().parse_args(
        ["--tree", "tree.nwk", "--trait-file", "traits.tsv"]
    )

    assert args.tree == "tree.nwk"
    assert args.trait_file == "traits.tsv"
    assert args.method == "fitch"
    assert not args.save_ancestral
