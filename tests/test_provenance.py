from pathlib import Path

from orthoglmm.provenance import sha256_file, write_provenance


def test_write_provenance_records_hashes_and_tolerates_git_state(tmp_path: Path):
    inp = tmp_path / "input.txt"
    inp.write_text("abc\n", encoding="utf-8")
    out = tmp_path / "output.txt"
    out.write_text("xyz\n", encoding="utf-8")
    prov = tmp_path / "run_provenance.json"

    write_provenance(
        prov,
        repo_root=Path.cwd(),
        argv=["tool", "--flag"],
        inputs=[inp],
        outputs=[out],
        extra={"stage": "unit-test"},
    )

    text = prov.read_text()
    assert '"stage": "unit-test"' in text
    assert sha256_file(inp) in text
    assert sha256_file(out) in text
