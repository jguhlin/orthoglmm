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
    assert (
        "legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired"
        in proc.stderr
    )
    assert "scripts/prepare_data.py" in proc.stderr


def test_pipeline_run_pipeline_reports_retirement():
    with pytest.raises(RuntimeError, match="retired"):
        pipeline.run_pipeline(object())


def test_pipeline_build_parser_reports_retirement():
    with pytest.raises(RuntimeError, match="retired"):
        pipeline.build_parser()


def test_pipeline_main_reports_retirement_directly():
    with pytest.raises(SystemExit) as exc:
        pipeline.main(["--anything"])

    assert "legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired" in str(
        exc.value
    )


def test_pipeline_retirement_message_and_reexports_are_available():
    message = pipeline.retirement_message()

    assert "scripts/prepare_data.py" in message
    assert pipeline.matrix_to_predictors is not None
    assert pipeline.generate_predictors_from_tree is not None
    assert pipeline.load_data is not None
