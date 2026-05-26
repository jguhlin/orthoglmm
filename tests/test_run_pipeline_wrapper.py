import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PIPELINE = REPO_ROOT / "scripts" / "run_pipeline.py"


def test_run_pipeline_help_exposes_fixed_trait_clade():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [sys.executable, str(RUN_PIPELINE), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "fixed_trait_clade" in proc.stdout


def test_run_pipeline_requires_species_tree_for_fixed_trait_clade(tmp_path: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        [
            sys.executable,
            str(RUN_PIPELINE),
            "--species-list",
            str(tmp_path / "species.txt"),
            "--cov-matrix",
            str(tmp_path / "cov.txt"),
            "--phenotype-file",
            str(tmp_path / "traits.tsv"),
            "--phenotype-columns",
            "trait",
            "--count-matrix",
            str(tmp_path / "counts.tsv"),
            "--solver-null-scheme",
            "fixed_trait_clade",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0
    assert "--species-tree is required when using --solver-null-scheme fixed_trait_clade" in proc.stderr
