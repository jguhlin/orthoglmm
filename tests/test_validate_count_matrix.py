from pathlib import Path
import subprocess
import sys


def test_validate_count_matrix_basic(tmp_path: Path):
    species = tmp_path / "species.txt"
    species.write_text("A_a\nB_b\nC_c\n", encoding="utf-8")

    counts = tmp_path / "counts.tsv"
    counts.write_text("OG\tA_a\tB_b\nOG1\t1\t0\n", encoding="utf-8")

    pheno = tmp_path / "pheno.tsv"
    pheno.write_text("Species\tTrait\nA_a\tyes\nB_b\tno\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "scripts/validate_count_matrix.py",
        "--count-matrix",
        str(counts),
        "--species-list",
        str(species),
        "--phenotype-file",
        str(pheno),
        "--sep",
        "\t",
    ]
    proc = subprocess.run(cmd, cwd=str(Path.cwd()), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    # Basic sanity: output mentions missing species (C_c) but still completes.
    assert "Species missing from matrix" in proc.stdout
    assert "Validation complete." in proc.stdout

