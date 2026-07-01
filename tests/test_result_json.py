from pathlib import Path

from orthoglmm.result_json import load_result_json


def test_load_result_json_returns_payload(tmp_path: Path) -> None:
    path = tmp_path / "OG1.json"
    path.write_text('{"orthogroup_id": "OG1", "value": 2}', encoding="utf-8")

    assert load_result_json(path) == {"orthogroup_id": "OG1", "value": 2}


def test_load_result_json_returns_error_record_for_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "OG_BAD.json"
    path.write_text("{not json", encoding="utf-8")

    out = load_result_json(path)

    assert out["orthogroup_id"] == "OG_BAD"
    assert "error" in out
