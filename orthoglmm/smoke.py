"""End-to-end smoke workflow for the tiny bundled example data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

import pandas as pd


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_example_dir() -> Path:
    candidates = [
        _repo_root() / "examples" / "v1_tiny_orthofinder",
        Path(sys.prefix) / "share" / "orthoglmm" / "examples" / "v1_tiny_orthofinder",
        Path(sysconfig.get_path("data"))
        / "share"
        / "orthoglmm"
        / "examples"
        / "v1_tiny_orthofinder",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _run_step(cmd: list[str], *, label: str, cwd: Path) -> dict[str, object]:
    print(f"\n== {label}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    started_at = time.time()
    env = os.environ.copy()
    repo_root = str(_repo_root())
    env["PYTHONPATH"] = (
        repo_root
        if not env.get("PYTHONPATH")
        else repo_root + os.pathsep + env["PYTHONPATH"]
    )
    result = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    elapsed = time.time() - started_at
    if result.returncode != 0:
        raise SystemExit(f"Smoke step failed ({result.returncode}): {label}")
    return {
        "label": label,
        "command": cmd,
        "elapsed_seconds": elapsed,
        "returncode": int(result.returncode),
    }


def _validate_example_dir(example_dir: Path) -> None:
    required = [
        "species.txt",
        "covariance.tsv",
        "traits.csv",
        "species_tree.nwk",
        "OrthoFinder/Results",
    ]
    missing = [str(example_dir / rel) for rel in required if not (example_dir / rel).exists()]
    if missing:
        raise SystemExit(
            "Tiny smoke example is incomplete. Missing: " + ", ".join(missing)
        )


def _validate_outputs(output_dir: Path) -> dict[str, object]:
    required = [
        output_dir / "prep.npz",
        output_dir / "solver/genome_wide_stats.csv",
        output_dir / "solver/genome_wide_stats.parquet",
        output_dir / "solver/solver_meta.json",
        output_dir / "solver/solver_summary.json",
        output_dir / "null_chunks/chunk0.parquet",
        output_dir / "null_chunks/chunk1.parquet",
        output_dir / "calibrated_genome_wide_stats.csv",
        output_dir / "calibrated_top_candidates.csv",
        output_dir / "calibrated_calibrator.json",
        output_dir / "calibrated_summary.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Smoke run did not produce expected outputs: " + ", ".join(missing))

    calibrated = pd.read_csv(output_dir / "calibrated_genome_wide_stats.csv")
    required_columns = {"empirical_p", "empirical_q", "calibration_status"}
    missing_columns = sorted(required_columns.difference(calibrated.columns))
    if missing_columns:
        raise SystemExit(
            "Calibrated smoke output is missing columns: " + ", ".join(missing_columns)
        )

    solver_summary = json.loads((output_dir / "solver/solver_summary.json").read_text())
    status_counts = (
        calibrated["calibration_status"].value_counts(dropna=False).to_dict()
        if "calibration_status" in calibrated
        else {}
    )
    return {
        "solver_rows": int(solver_summary["results"]["row_count"]),
        "calibrated_rows": int(len(calibrated)),
        "calibration_status_counts": status_counts,
        "solver_runtime_seconds": float(
            solver_summary.get("runtime", {}).get("elapsed_seconds", 0.0)
        ),
    }


def run_smoke(args: argparse.Namespace) -> Path:
    """Run the tiny V1 smoke workflow and return the output directory."""

    example_dir = Path(args.example_dir or default_example_dir()).resolve()
    _validate_example_dir(example_dir)

    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
        if output_dir.exists() and args.overwrite:
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path(tempfile.mkdtemp(prefix="orthoglmm_v1_smoke_"))

    cwd = _repo_root()
    py = sys.executable
    steps: list[dict[str, object]] = []
    steps.append(
        _run_step(
            [
                py,
                "-m",
                "orthoglmm.prepare_data_cli",
                "--species-list",
                str(example_dir / "species.txt"),
                "--cov-matrix",
                str(example_dir / "covariance.tsv"),
                "--phenotype-file",
                str(example_dir / "traits.csv"),
                "--phenotype-column",
                "Trait",
                "--busco-column",
                "BUSCO",
                "--covariate-columns",
                "GC",
                "--out-prefix",
                str(output_dir / "prep"),
            ],
            label="prepare tiny fixture",
            cwd=cwd,
        )
    )
    steps.append(
        _run_step(
            [
                py,
                "-m",
                "orthoglmm.run_ridge_solver_cli",
                "--prep-npz",
                str(output_dir / "prep.npz"),
                "--orthofinder-results",
                str(example_dir / "OrthoFinder" / "Results"),
                "--auto-rho",
                "--ridge-lambda",
                "0.05",
                "--output-dir",
                str(output_dir / "solver"),
                "--out-format",
                "both",
            ],
            label="observed solver scan",
            cwd=cwd,
        )
    )
    common_calibrate = [
        py,
        "-m",
        "orthoglmm.calibrate_results_cli",
        "--genome-wide",
        str(output_dir / "solver/genome_wide_stats.csv"),
        "--prep-npz",
        str(output_dir / "prep.npz"),
        "--calibration-backend",
        "solver_permutation",
        "--solver-meta",
        str(output_dir / "solver/solver_meta.json"),
        "--species-tree",
        str(example_dir / "species_tree.nwk"),
        "--trait-name",
        "Trait",
        "--solver-null-scheme",
        "fixed_trait_clade",
        "--solver-null-binning",
        "hybrid",
        "--solver-null-ogs",
        str(args.solver_null_ogs),
        "--solver-reps-per-bin",
        "1",
        "--solver-null-perms",
        str(args.solver_null_perms),
        "--solver-null-min-pool",
        "1",
    ]
    steps.append(
        _run_step(
            [
                *common_calibrate,
                "--solver-null-task",
                "fit",
                "--solver-null-n-chunks",
                "2",
                "--solver-null-chunk-indices",
                "0-1",
                "--solver-null-workers",
                "2",
                "--solver-null-output-dir",
                str(output_dir / "null_chunks"),
                "--resume",
                "--out-prefix",
                str(output_dir / "null_fit"),
            ],
            label="packed solver-null fit",
            cwd=cwd,
        )
    )
    steps.append(
        _run_step(
            [
                *common_calibrate,
                "--solver-null-task",
                "apply",
                "--solver-null-input",
                str(output_dir / "null_chunks/chunk*.parquet"),
                "--out-prefix",
                str(output_dir / "calibrated"),
            ],
            label="apply solver-null calibration",
            cwd=cwd,
        )
    )
    steps.append(
        _run_step(
            [
                py,
                "-m",
                "orthoglmm.tools",
                "summarize",
                "--results",
                str(output_dir / "calibrated_genome_wide_stats.csv"),
                "--out",
                str(output_dir / "calibrated_summary.json"),
            ],
            label="summarize calibrated results",
            cwd=cwd,
        )
    )
    validation = _validate_outputs(output_dir)
    summary = {
        "example_dir": str(example_dir),
        "output_dir": str(output_dir),
        "steps": steps,
        "validation": validation,
    }
    (output_dir / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    print("\nSmoke test passed")
    print(f"  output_dir: {output_dir}")
    print(f"  solver_rows: {validation['solver_rows']}")
    print(f"  calibrated_rows: {validation['calibrated_rows']}")
    print(f"  calibration_status_counts: {validation['calibration_status_counts']}")
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the tiny OrthoGLMM V1 smoke workflow.")
    p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to a temporary /tmp/orthoglmm_v1_smoke_* directory.",
    )
    p.add_argument(
        "--example-dir",
        default=None,
        help=(
            "Tiny example directory. Defaults to source-checkout examples or "
            "installed package data."
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete --output-dir before running when it already exists.",
    )
    p.add_argument("--solver-null-ogs", type=int, default=4)
    p.add_argument("--solver-null-perms", type=int, default=4)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_smoke(args)


if __name__ == "__main__":
    main()
