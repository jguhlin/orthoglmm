from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_solver_matrix_mode_runs_and_emits_rows(tmp_path: Path):
    # Minimal synthetic prep.npz bundle
    species_list = np.array(["A_a", "B_b", "C_c"], dtype=str)
    phylo_cov = np.eye(3, dtype=float)
    phenotype = np.array([1.0, 0.0, 1.0], dtype=float)
    busco = np.array([], dtype=float)
    covariates = np.empty((3, 0), dtype=float)
    bridge_weights = np.ones(3, dtype=float)
    pc_covariates = np.empty((3, 0), dtype=float)
    n_eff = np.array([3.0], dtype=float)

    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=species_list,
        phylo_cov=phylo_cov,
        phenotype=phenotype,
        busco=busco,
        covariates=covariates,
        bridge_weights=bridge_weights,
        pc_covariates=pc_covariates,
        n_eff=n_eff,
    )

    # Simple count matrix: two families with different patterns
    counts_path = tmp_path / "counts.tsv"
    counts_path.write_text(
        "OG\tA_a\tB_b\tC_c\n"
        "OG1\t1\t0\t1\n"
        "OG2\t0\t2\t0\n",
        encoding="utf-8",
    )

    out_csv = tmp_path / "stats.csv"
    out_meta = tmp_path / "meta.json"

    cmd = [
        sys.executable,
        "scripts/run_ridge_solver.py",
        "--prep-npz",
        str(prep_path),
        "--count-matrix",
        str(counts_path),
        "--count-matrix-sep",
        "\t",
        "--ridge-lambda",
        "0.1",
        "--neff-threshold",
        "1.0",
        "--rho-blend",
        "0.0",
        "--out-csv",
        str(out_csv),
        "--out-meta",
        str(out_meta),
        "--checkpoint-every",
        "2",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, cwd=str(Path.cwd()), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    assert out_csv.exists()
    df = pd.read_csv(out_csv)

    # Expect 2 test modes per family
    assert set(df["orthogroup_id"]) == {"OG1", "OG2"}
    assert set(df["test_mode"]) == {"presence_absence", "copy_number"}
    assert set(df["predictor_source"]) == {"matrix"}
    # Basic sanity: numeric columns present and finite
    for col in ["beta", "se", "z_score"]:
        assert col in df.columns
        assert np.all(np.isfinite(df[col].astype(float)))
    assert (tmp_path / "checkpoints" / "stats.checkpoint.csv").exists()
    assert not (tmp_path / "stats.checkpoint.csv").exists()
    assert df.duplicated(["orthogroup_id", "test_mode"]).sum() == 0
