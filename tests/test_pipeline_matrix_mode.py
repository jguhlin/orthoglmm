import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_matrix_mode_runs_without_tree_or_nodes(tmp_path: Path):
    # Species list
    species_txt = tmp_path / "species.txt"
    species_txt.write_text("A_a\nB_b\nC_c\n", encoding="utf-8")

    # Covariance (3x3 identity)
    cov_txt = tmp_path / "cov.txt"
    cov_txt.write_text("1 0 0\n0 1 0\n0 0 1\n", encoding="utf-8")

    # Phenotype table
    pheno_tsv = tmp_path / "pheno.tsv"
    pheno_tsv.write_text("Species\tTrait\nA_a\tyes\nB_b\tno\nC_c\tyes\n", encoding="utf-8")

    # Simple count matrix with one family
    counts_tsv = tmp_path / "counts.tsv"
    counts_tsv.write_text("OG\tA_a\tB_b\tC_c\nOG_MAT\t1\t0\t1\n", encoding="utf-8")

    out_json = tmp_path / "OG_MAT.json"

    cmd = [
        sys.executable,
        "-m",
        "orthoglmm.pipeline",
        "--orthogroup_id",
        "OG_MAT",
        "--count_matrix",
        str(counts_tsv),
        "--species_list",
        str(species_txt),
        "--cov_matrix",
        str(cov_txt),
        "--phenotype_file",
        str(pheno_tsv),
        "--phenotype_column",
        "Trait",
        "--species_tree",
        "SpeciesTree.tre",  # unused in matrix mode
        "--no-run-node-tests",
        "--svi-steps",
        "200",
        "--posterior-samples",
        "200",
        "--output_file",
        str(out_json),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(Path.cwd()), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()

    rec = json.loads(out_json.read_text())
    assert rec.get("orthogroup_id") == "OG_MAT"
    assert rec.get("predictor_source") == "matrix"
    # Node tests should be absent in matrix mode
    assert "node_tests" not in rec
