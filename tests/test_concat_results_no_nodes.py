from pathlib import Path
import json
import os
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_concat_results_handles_missing_node_tests(tmp_path: Path):
    # Minimal legacy SVI-style JSON with only main tests and no node_tests.
    og = "OG_TEST"
    rec = {
        "orthogroup_id": og,
        "gene_presence_enrichment": {
            "effect": 0.5,
            "ci_low": 0.1,
            "ci_high": 0.9,
            "bayes_p": 0.01,
        },
        "gene_copynumber_enrichment": {
            "effect": 0.2,
            "ci_low": -0.1,
            "ci_high": 0.5,
            "bayes_p": 0.2,
        },
        # No node_tests field
    }
    json_path = tmp_path / f"{og}.json"
    json_path.write_text(json.dumps(rec), encoding="utf-8")

    summary_csv = tmp_path / "summary_main_tests.csv"
    nodes_csv = tmp_path / "summary_node_tests.csv"
    metrics_csv = tmp_path / "summary_metrics.csv"

    cmd = [
        sys.executable,
        "-m",
        "orthoglmm.concat_results",
        "--results_glob",
        str(json_path),
        "--summary_csv",
        str(summary_csv),
        "--nodes_csv",
        str(nodes_csv),
        "--metrics_csv",
        str(metrics_csv),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Main summary and metrics should be created; nodes CSV may be absent or empty,
    # but the absence of node_tests must not cause a crash.
    assert summary_csv.exists()
    assert metrics_csv.exists()
