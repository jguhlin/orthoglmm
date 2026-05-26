import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


try:  # pragma: no cover - guard for environments without JAX/NumPyro
    import numpyro  # type: ignore
except Exception:  # pragma: no cover
    numpyro = None


skip_no_numpyro = pytest.mark.skipif(
    numpyro is None, reason="NumPyro not installed; pipeline CLI exercises numpyro/JAX"
)
REPO_ROOT = Path(__file__).resolve().parents[1]


def write_minimal_inputs(tmp: Path):
    # Species list
    (tmp / "species.txt").write_text("A_a\nB_b\n", encoding="utf-8")
    # 2x2 covariance (identity)
    (tmp / "cov.txt").write_text("1 0\n0 1\n", encoding="utf-8")
    # Phenotype TSV
    (tmp / "pheno.tsv").write_text(
        "Species\tEusocial\nA_a\tyes\nB_b\tno\n", encoding="utf-8"
    )
    # Species tree
    (tmp / "SpeciesTree.tre").write_text("(A_a,B_b);\n", encoding="utf-8")


def run_pipeline(tmp: Path, args: list[str]):
    cmd = [sys.executable, "-m", "orthoglmm.pipeline", *args]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        cmd,
        cwd=str(tmp),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@skip_no_numpyro
def test_missing_gene_tree_writes_error_and_stderr(tmp_path: Path):
    tmp = tmp_path
    write_minimal_inputs(tmp)

    og = "OG000TEST"
    out_json = tmp / f"{og}.json"

    # gene_tree_dir exists but has no <OG>_tree.txt
    (tmp / "trees").mkdir()

    proc = run_pipeline(
        tmp,
        [
            "--orthogroup_id",
            og,
            "--gene_tree_dir",
            "trees",
            "--species_list",
            "species.txt",
            "--cov_matrix",
            "cov.txt",
            "--phenotype_file",
            "pheno.tsv",
            "--phenotype_column",
            "Eusocial",
            "--species_tree",
            "SpeciesTree.tre",
            "--output_file",
            str(out_json),
        ],
    )

    # Non-zero exit and stderr message
    assert proc.returncode != 0, proc
    assert "Error loading gene tree" in proc.stderr
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    assert data.get("orthogroup_id") == og
    assert "error" in data and "Error loading gene tree" in data["error"]


@skip_no_numpyro
def test_quick_smoke_run_no_node_tests(tmp_path: Path):
    tmp = tmp_path
    write_minimal_inputs(tmp)

    # Minimal gene tree with both species
    trees = tmp / "trees"
    trees.mkdir()
    og = "OG000SMOKE"
    (trees / f"{og}_tree.txt").write_text("(A_a,B_b);\n", encoding="utf-8")
    out_json = tmp / f"{og}.json"

    proc = run_pipeline(
        tmp,
        [
            "--orthogroup_id",
            og,
            "--gene_tree_dir",
            "trees",
            "--species_list",
            "species.txt",
            "--cov_matrix",
            "cov.txt",
            "--phenotype_file",
            "pheno.tsv",
            "--phenotype_column",
            "Eusocial",
            "--species_tree",
            "SpeciesTree.tre",
            "--no-run-node-tests",
            "--svi-steps",
            "10",
            "--posterior-samples",
            "20",
            "--disable-jit",
            "--threads",
            "1",
            "--output_file",
            str(out_json),
        ],
    )

    # Expect success and a JSON with orthogroup_id and schema_version
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    assert data.get("orthogroup_id") == og
    assert data.get("schema_version") == 2
