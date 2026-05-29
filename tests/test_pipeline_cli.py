import os
import subprocess
import sys
from pathlib import Path

import pytest

from orthoglmm import pipeline


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_module_cli_reports_retirement(tmp_path: Path):
    cmd = [sys.executable, "-m", "orthoglmm.pipeline"]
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
    assert "legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired" in proc.stderr
    assert "scripts/prepare_data.py" in proc.stderr


def test_pipeline_run_pipeline_reports_retirement():
    with pytest.raises(RuntimeError, match="retired"):
        pipeline.run_pipeline(object())


def test_pipeline_build_parser_reports_retirement():
    with pytest.raises(RuntimeError, match="retired"):
        pipeline.build_parser()
