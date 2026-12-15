import os
import json
from argparse import Namespace
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from hypothesis import assume, given, strategies as st

from scripts.run_pipeline import (
    _flatten_config_mapping,
    _run,
    _resolve_pipeline_solver_null_binning,
    _resolve_pipeline_solver_null_scheme,
    build_calibrate_command,
    build_parser,
    build_prepare_command,
    build_qq_command,
    build_solver_command,
    load_pipeline_config,
    main as pipeline_main,
    parse_pipeline_args,
    pipeline_config_template,
    run_one_trait,
    validate_pipeline_args,
    write_pipeline_config_template,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PIPELINE = REPO_ROOT / "scripts" / "run_pipeline.py"


def test_run_pipeline_help_exposes_fixed_trait_clade():
    proc = subprocess.run(
        [sys.executable, str(RUN_PIPELINE), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "fixed_trait_clade" in proc.stdout


def test_orthoglmm_pipeline_help_exposes_pipeline_parser():
    proc = subprocess.run(
        [sys.executable, "-m", "orthoglmm.tools", "pipeline", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "Run the full OrthoGLMM deterministic pipeline" in proc.stdout
    assert "--write-config-template" in proc.stdout


def test_orthoglmm_pipeline_template_and_dry_run_cli(tmp_path: Path):
    template_path = tmp_path / "run.toml"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "orthoglmm.tools",
            "pipeline",
            "--write-config-template",
            str(template_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert template_path.exists()
    assert "Wrote pipeline config template" in proc.stdout

    config_path = tmp_path / "dry.toml"
    config_path.write_text(
        """
[inputs]
species_list = "species.txt"
cov_matrix = "cov.txt"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA"]

[gene_data]
count_matrix = "counts.tsv"

[calibration]
preset = "smoke"

[output]
outdir = "runs/from_cli"
out_format = "csv"
""",
        encoding="utf-8",
    )
    dry = subprocess.run(
        [
            sys.executable,
            "-m",
            "orthoglmm.tools",
            "pipeline",
            "--config",
            str(config_path),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert dry.returncode == 0
    assert "dry-run" in dry.stdout
    assert "-m orthoglmm.prepare_data_cli" in dry.stdout
    assert "-m orthoglmm.calibrate_results_cli" in dry.stdout
    assert "/output/genome_wide_stats.csv" in dry.stdout
    assert "/output/calibrated_summary.json" in dry.stdout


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
    assert (
        "--species-tree is required when using --solver-null-scheme fixed_trait_clade"
        in proc.stderr
    )


def _pipeline_args_with_species_tree(tmp_path: Path) -> list[str]:
    return [
        "--species-list",
        "species.txt",
        "--cov-matrix",
        "cov.txt",
        "--phenotype-file",
        "traits.tsv",
        "--phenotype-columns",
        "TraitA",
        "TraitB",
        "--count-matrix",
        "counts.tsv",
        "--covariate-columns",
        "GC",
        "BUSCO",
        "--species-tree",
        "species.nwk",
        "--outdir",
        str(tmp_path),
    ]


def _pipeline_args_without_species_tree() -> list[str]:
    return [
        "--species-list",
        "species.txt",
        "--cov-matrix",
        "cov.txt",
        "--phenotype-file",
        "traits.tsv",
        "--phenotype-columns",
        "TraitA",
        "--count-matrix",
        "counts.tsv",
    ]


def test_run_pipeline_parser_defaults_to_clade_nulls_with_species_tree(tmp_path: Path):
    parser = build_parser()
    args = parser.parse_args(_pipeline_args_with_species_tree(tmp_path))

    validate_pipeline_args(args, parser)
    assert args.solver_null_scheme == "auto"
    assert args.solver_null_binning == "auto"
    assert _resolve_pipeline_solver_null_scheme(args) == "fixed_trait_clade"
    assert _resolve_pipeline_solver_null_binning(args) == "hybrid"
    assert args.solver_null_ogs == 400
    assert args.solver_null_perms == 200
    assert args.phenotype_columns == ["TraitA", "TraitB"]
    assert args.covariate_columns == ["GC", "BUSCO"]
    assert args.count_matrix == "counts.tsv"


def test_run_pipeline_validation_requires_tree_for_clade_nulls():
    parser = build_parser()
    missing_tree = parser.parse_args(
        [*_pipeline_args_without_species_tree(), "--solver-null-scheme", "clade"]
    )
    try:
        validate_pipeline_args(missing_tree, parser)
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError(
            "expected parser error for clade calibration without species tree"
        )


def test_run_pipeline_auto_nulls_without_species_tree_use_phylo_matched():
    no_tree_auto = parse_pipeline_args(_pipeline_args_without_species_tree())

    assert _resolve_pipeline_solver_null_scheme(no_tree_auto) == "phylo_matched"
    assert _resolve_pipeline_solver_null_binning(no_tree_auto) == "matched"


def test_run_pipeline_config_file_and_presets(tmp_path: Path):
    config = {
        "inputs": {
            "species_list": "species.txt",
            "cov_matrix": "cov.txt",
            "phenotype_file": "traits.tsv",
            "phenotype_columns": ["TraitA", "TraitB"],
            "species_tree": "species.nwk",
        },
        "gene_data": {"count_matrix": "counts.tsv", "count_matrix_sep": "\\t"},
        "calibration": {"preset": "smoke", "solver_null_ogs": 12},
        "output": {"outdir": "runs/from_config"},
    }
    config_path = tmp_path / "pipeline.json"
    config_path.write_text(json.dumps(config))

    loaded = load_pipeline_config(config_path)
    assert loaded["species_list"] == "species.txt"
    assert loaded["phenotype_columns"] == ["TraitA", "TraitB"]

    args = parse_pipeline_args(
        [
            "--config",
            str(config_path),
            "--preset",
            "deep",
            "--outdir",
            str(tmp_path / "override"),
        ]
    )

    assert args.phenotype_columns == ["TraitA", "TraitB"]
    assert args.count_matrix == "counts.tsv"
    assert args.preset == "deep"
    assert args.solver_null_ogs == 12
    assert args.solver_null_perms == 1000
    assert args.solver_reps_per_bin == 10
    assert args.solver_null_min_pool == 1000
    assert args.outdir == str(tmp_path / "override")


def test_run_pipeline_yaml_config(tmp_path: Path):
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        """
species-list: species.txt
cov-matrix: cov.txt
phenotype-file: traits.tsv
phenotype-columns: [TraitA]
count-matrix: counts.tsv
preset: smoke
"""
    )

    args = parse_pipeline_args(["--config", str(config_path)])

    assert args.species_list == "species.txt"
    assert args.phenotype_columns == ["TraitA"]
    assert args.count_matrix == "counts.tsv"
    assert args.solver_null_perms == 25


def test_run_pipeline_toml_config(tmp_path: Path):
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        """
[inputs]
species_list = "species.txt"
cov_matrix = "cov.txt"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA", "TraitB"]
species_tree = "species.tre"

[gene_data]
count_matrix = "counts.tsv"

[calibration]
preset = "smoke"
solver_null_scheme = "auto"

[output]
outdir = "runs/from_toml"
out_format = "csv"
""",
        encoding="utf-8",
    )

    loaded = load_pipeline_config(config_path)
    assert loaded["species_list"] == "species.txt"
    assert loaded["phenotype_columns"] == ["TraitA", "TraitB"]

    args = parse_pipeline_args(["--config", str(config_path)])

    assert args.species_list == "species.txt"
    assert args.phenotype_columns == ["TraitA", "TraitB"]
    assert args.count_matrix == "counts.tsv"
    assert args.solver_null_perms == 25
    assert args.outdir == "runs/from_toml"
    assert args.out_format == "csv"


@given(
    section=st.text(
        alphabet=st.characters(whitelist_categories=("Ll",), min_codepoint=97),
        min_size=1,
        max_size=8,
    ),
    keys=st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=("Ll",), min_codepoint=97),
            min_size=1,
            max_size=8,
        ),
        min_size=1,
        max_size=6,
        unique=True,
    ),
    values=st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=6),
)
def test_pipeline_config_flattening_normalizes_nested_keys(section, keys, values):
    values = values[: len(keys)]
    assume(len(values) == len(keys))
    nested = {
        section: {key.replace("_", "-"): value for key, value in zip(keys, values)}
    }

    flat = _flatten_config_mapping(nested)

    assert flat == {key: value for key, value in zip(keys, values)}


def test_run_pipeline_template_and_dry_run(tmp_path: Path, capsys):
    template_path = tmp_path / "run.toml"

    written = write_pipeline_config_template(template_path)

    assert written == template_path
    template = template_path.read_text()
    assert template == pipeline_config_template(template_path)
    assert 'solver_null_scheme = "auto"' in template
    assert 'preset = "standard"' in template
    assert 'out_format = "both"' in template

    pipeline_main(["--write-config-template", str(tmp_path / "main_template.toml")])
    assert (tmp_path / "main_template.toml").exists()
    assert "Wrote pipeline config template" in capsys.readouterr().out

    yaml_template = tmp_path / "run.yaml"
    write_pipeline_config_template(yaml_template)
    assert "solver_null_scheme: auto" in yaml_template.read_text()

    dry_dir = tmp_path / "dry"
    pipeline_main(
        [
            "--species-list",
            "species.txt",
            "--cov-matrix",
            "cov.txt",
            "--phenotype-file",
            "traits.tsv",
            "--phenotype-columns",
            "TraitA",
            "--count-matrix",
            "counts.tsv",
            "--dry-run",
            "--outdir",
            str(dry_dir),
        ]
    )
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "orthoglmm.prepare_data_cli" in out
    assert "orthoglmm.calibrate_results_cli" in out
    assert "orthoglmm.tools summarize" in out
    assert "/output/genome_wide_stats.csv" in out
    assert "/output/calibrated_summary.json" in out
    assert not (dry_dir / "TraitA").exists()


def test_run_pipeline_config_cli_gene_source_override(tmp_path: Path):
    config_path = tmp_path / "pipeline.json"
    config_path.write_text(
        json.dumps(
            {
                "species_list": "species.txt",
                "cov_matrix": "cov.txt",
                "phenotype_file": "traits.tsv",
                "phenotype_columns": ["TraitA"],
                "count_matrix": "counts.tsv",
            }
        )
    )

    args = parse_pipeline_args(
        [
            "--config",
            str(config_path),
            "--gene-tree-glob",
            "trees/*.nwk",
        ]
    )

    assert args.count_matrix is None
    assert args.gene_tree_glob == "trees/*.nwk"


def _pipeline_args(**overrides):
    base = dict(
        species_list="species.txt",
        cov_matrix="cov.txt",
        phenotype_file="traits.tsv",
        busco_column=None,
        covariate_columns=None,
        count_matrix="counts.tsv",
        count_matrix_sep="\t",
        matrix_cache=None,
        build_matrix_cache=False,
        matrix_cache_layout="dense",
        matrix_read_batch_size=20000,
        feature_matrix_read_chunksize=20000,
        gene_tree_list=None,
        gene_tree_glob=None,
        ridge_lambda=0.05,
        neff_threshold=15.0,
        solver_backend="auto",
        max_pql_dim=512,
        solver_null_ogs=11,
        solver_null_perms=22,
        solver_null_scheme="fixed_trait_clade",
        solver_null_binning="matched",
        solver_null_min_pool=33,
        solver_presence_bins=4,
        solver_copy_bins=5,
        solver_reps_per_bin=6,
        seed=7,
        top_n=8,
        species_tree="species.nwk",
        outdir="runs",
        out_format="both",
        dry_run=False,
    )
    base.update(overrides)
    return Namespace(**base)


def test_run_pipeline_command_builders_preserve_multi_covariates_and_count_matrix():
    args = _pipeline_args(covariate_columns=["GC", "BUSCO"], busco_column="BUSCO")

    prep = build_prepare_command(args, "Trait", "out/Trait/prep")
    solver = build_solver_command(
        args,
        "out/Trait/prep",
        "out/Trait/output",
        "stats.csv",
        "meta.json",
        "solver_summary.json",
    )
    calibrate = build_calibrate_command(
        args, "out/Trait/prep", "stats.csv", "meta.json", "calibrated"
    )
    qq = build_qq_command("calibrated", "qq")

    cov_idx = prep.index("--covariate-columns")
    assert prep[cov_idx : cov_idx + 3] == ["--covariate-columns", "GC", "BUSCO"]
    assert prep[prep.index("--busco-column") + 1] == "BUSCO"
    assert solver[solver.index("--count-matrix") + 1] == "counts.tsv"
    assert solver[solver.index("--count-matrix-sep") + 1] == "\t"
    assert solver[solver.index("--out-format") + 1] == "both"
    assert solver[solver.index("--output-dir") + 1] == "out/Trait/output"
    assert solver[solver.index("--out-summary") + 1] == "solver_summary.json"
    assert calibrate[calibrate.index("--species-tree") + 1] == "species.nwk"
    assert calibrate[calibrate.index("--solver-null-ogs") + 1] == "11"
    assert qq == [
        sys.executable,
        "-m",
        "orthoglmm.qq_plots",
        "--summary_csv",
        "calibrated_genome_wide_stats.csv",
        "--outdir",
        "qq",
    ]


def test_run_pipeline_forwards_matrix_cache_and_backend_options():
    args = _pipeline_args(
        matrix_cache="counts.cache",
        build_matrix_cache=True,
        matrix_cache_layout="sparse",
        matrix_read_batch_size=123,
        feature_matrix_read_chunksize=45,
        solver_backend="pc_ridge",
        max_pql_dim=77,
        pql_iterations=2,
        solver_maxiter=222,
        firth_policy="auto",
        firth_max_iter=13,
        firth_tol=1e-4,
    )

    solver = build_solver_command(
        args,
        "prep",
        "output",
        "stats.csv",
        "meta.json",
        "solver_summary.json",
    )
    calibrate = build_calibrate_command(
        args, "prep", "stats.csv", "meta.json", "calibrated"
    )

    assert "--build-matrix-cache" in solver
    for cmd in (solver, calibrate):
        assert cmd[cmd.index("--matrix-cache") + 1] == "counts.cache"
        assert cmd[cmd.index("--matrix-cache-layout") + 1] == "sparse"
        assert cmd[cmd.index("--matrix-read-batch-size") + 1] == "123"
        assert cmd[cmd.index("--feature-matrix-read-chunksize") + 1] == "45"
        assert cmd[cmd.index("--solver-backend") + 1] == "pc_ridge"
        assert cmd[cmd.index("--max-pql-dim") + 1] == "77"
        assert cmd[cmd.index("--pql-iterations") + 1] == "2"
        assert cmd[cmd.index("--solver-maxiter") + 1] == "222"
        assert cmd[cmd.index("--firth-policy") + 1] == "auto"
        assert cmd[cmd.index("--firth-max-iter") + 1] == "13"
        assert cmd[cmd.index("--firth-tol") + 1] == "0.0001"


def test_run_pipeline_gene_tree_sources_and_non_clade_calibration():
    list_args = _pipeline_args(
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list="trees.txt",
        solver_null_scheme="phylo_matched",
    )
    glob_args = _pipeline_args(
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_glob="data/*.nwk",
        gene_tree_list=None,
        species_tree=None,
        solver_null_scheme="iid",
    )

    list_solver = build_solver_command(
        list_args,
        "prep",
        "output",
        "stats.csv",
        "meta.json",
        "solver_summary.json",
    )
    glob_cal = build_calibrate_command(
        glob_args, "prep", "stats.csv", "meta.json", "calibrated"
    )

    assert list_solver[list_solver.index("--gene-tree-list") + 1] == "trees.txt"
    assert "--species-tree" not in glob_cal
    assert glob_cal[glob_cal.index("--gene-tree-glob") + 1] == "data/*.nwk"

    auto_args = _pipeline_args(
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_glob="data/*.nwk",
        gene_tree_list=None,
        species_tree=None,
        solver_null_scheme="auto",
        solver_null_binning="auto",
    )
    auto_cal = build_calibrate_command(
        auto_args, "prep", "stats.csv", "meta.json", "calibrated"
    )
    assert auto_cal[auto_cal.index("--solver-null-scheme") + 1] == "phylo_matched"
    assert auto_cal[auto_cal.index("--solver-null-binning") + 1] == "matched"
    assert "--species-tree" not in auto_cal


def test_run_one_trait_uses_builders_without_executing_subprocesses(
    tmp_path: Path, monkeypatch
):
    args = _pipeline_args(
        outdir=str(tmp_path),
        covariate_columns=["GC"],
        busco_column="BUSCO",
    )
    calls = []

    def fake_run(cmd, label):
        calls.append((cmd, label))

    monkeypatch.setattr("scripts.run_pipeline._run", fake_run)

    trait_dir = run_one_trait(args, "Trait")

    assert trait_dir == tmp_path / "Trait"
    assert trait_dir.exists()
    assert len(calls) == 6
    assert calls[5][0][1:4] == ["-m", "orthoglmm.tools", "shortlist"]
    assert calls[0][0][1:3] == ["-m", "orthoglmm.prepare_data_cli"]
    assert calls[1][0][1:3] == ["-m", "orthoglmm.run_ridge_solver_cli"]
    assert calls[2][0][1:3] == ["-m", "orthoglmm.calibrate_results_cli"]
    assert calls[3][0][1:3] == ["-m", "orthoglmm.qq_plots"]
    assert calls[4][0][1:4] == ["-m", "orthoglmm.tools", "summarize"]
    assert calls[1][0][calls[1][0].index("--output-dir") + 1] == str(
        tmp_path / "Trait" / "output"
    )
    assert calls[1][0][calls[1][0].index("--out-summary") + 1] == str(
        tmp_path / "Trait" / "output" / "solver_summary.json"
    )
    assert all("[Trait]" in label for _, label in calls)


def test_run_pipeline_run_helper_success_and_failure(monkeypatch, capsys):
    class Result:
        def __init__(self, returncode):
            self.returncode = returncode

    calls = []

    def fake_run(cmd, check=False, env=None):
        calls.append((cmd, check, env))
        return Result(0)

    monkeypatch.setattr("scripts.run_pipeline.subprocess.run", fake_run)
    record = _run(["echo", "ok"], "success step")
    assert len(calls) == 1
    assert calls[0][0:2] == (["echo", "ok"], False)
    assert str(REPO_ROOT) in calls[0][2]["PYTHONPATH"].split(os.pathsep)
    assert record["label"] == "success step"
    assert record["returncode"] == 0
    assert record["elapsed_seconds"] >= 0.0
    assert "child_max_rss_mb_cumulative" in record["resources"]
    assert "success step" in capsys.readouterr().out

    def fake_fail(cmd, check=False, env=None):
        return Result(9)

    monkeypatch.setattr("scripts.run_pipeline.subprocess.run", fake_fail)
    try:
        _run(["false"], "failed step")
    except SystemExit as exc:
        assert exc.code == 9
    else:
        raise AssertionError("expected SystemExit from failed subprocess")
    assert "FAILED" in capsys.readouterr().err


def test_run_pipeline_main_orchestrates_multiple_traits_without_subprocesses(
    tmp_path: Path, monkeypatch, capsys
):
    seen_traits = []

    def fake_run_one_trait(args, trait, step_records=None):
        seen_traits.append((trait, args.outdir))
        path = Path(args.outdir) / trait
        path.mkdir(parents=True)
        if step_records is not None:
            step_records.append({"trait": trait, "step": "fake"})
        return path

    monkeypatch.setattr("scripts.run_pipeline.run_one_trait", fake_run_one_trait)

    pipeline_main(
        [
            "--species-list",
            "species.txt",
            "--cov-matrix",
            "cov.txt",
            "--phenotype-file",
            "traits.tsv",
            "--phenotype-columns",
            "TraitA",
            "TraitB",
            "--count-matrix",
            "counts.tsv",
            "--species-tree",
            "species.nwk",
            "--outdir",
            str(tmp_path),
        ]
    )

    assert seen_traits == [("TraitA", str(tmp_path)), ("TraitB", str(tmp_path))]
    out = capsys.readouterr().out
    assert "Pipeline complete" in out
    assert "TraitA:" in out
    assert "TraitB:" in out


def test_installed_console_scripts_target_packaged_modules():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts = pyproject["project"]["scripts"]
    tasks = pyproject["tool"]["pixi"]["tasks"]

    assert scripts["orthoglmm"] == "orthoglmm.tools:main"
    assert scripts["orthoglmm-solver"] == "orthoglmm.run_ridge_solver_cli:main"
    assert "orthoglmm-laplace" not in scripts
    assert all(not target.startswith("scripts.") for target in scripts.values())

    assert tasks["solver"] == "python -m orthoglmm.run_ridge_solver_cli"
    assert tasks["orthoglmm-solver"] == "python -m orthoglmm.run_ridge_solver_cli"
    assert "orthoglmm-laplace" not in tasks
    assert "bench-laplace" not in tasks


@pytest.mark.parametrize(("source", "matrix", "sep"), [
    ({"count_matrix": "counts.csv"}, "counts.csv", "auto"),
    ({"feature_matrix": "features.csv", "feature_matrix_sep": ","}, "features.csv", ","),
    ({"orthofinder_results": "Results", "feature_matrix_sep": ","},
     "out/orthofinder_features_matrix.tsv", "\t"),
    ({"gene_tree_glob": "*.nwk"}, None, None),
])
def test_build_shortlist_command_selects_matrix(source, matrix, sep):
    from orthoglmm_script_impl.run_pipeline import build_shortlist_command

    cmd = build_shortlist_command(Namespace(**source), "prep", "cal", Path("out"))
    assert cmd[1:8] == [
        "-m", "orthoglmm.tools", "shortlist", "--results",
        "cal_genome_wide_stats.csv", "--outdir", "out",
    ]
    expected = [] if matrix is None else [
        "--prep-npz", "prep.npz", "--feature-matrix", matrix, "--feature-matrix-sep", sep,
    ]
    assert cmd[8:] == expected
