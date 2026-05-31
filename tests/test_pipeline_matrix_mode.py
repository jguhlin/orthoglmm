import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_matrix_mode_is_retired(tmp_path: Path):
    counts_tsv = tmp_path / "counts.tsv"
    counts_tsv.write_text("OG\tA_a\tB_b\nOG_MAT\t1\t0\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "orthoglmm.pipeline",
        "--orthogroup_id",
        "OG_MAT",
        "--count_matrix",
        str(counts_tsv),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0
    assert (
        "legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired"
        in proc.stderr
    )
