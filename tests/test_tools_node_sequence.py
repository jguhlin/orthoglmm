from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import pytest

from orthoglmm import tools


def _node_scan_args(**overrides):
    values = {
        "min_clade_size": 3,
        "min_out_size": 10,
        "min_total_positives": 2,
        "node_prefilter_topk": 100,
        "node_prefilter_min_abs_score": 0.25,
        "node_screen_backend": "jax-ridge",
        "node_screen_topk": 50,
        "node_screen_ridge_lambda": 0.01,
        "node_screen_irls_steps": 4,
        "node_screen_pad_nodes": 128,
        "node_prune_similarity": 0.95,
        "node_null_perms": 99,
        "clade_blocks": 4,
        "ridge_lambda": 1e-4,
        "focal_ridge_lambda": 1e-4,
        "neff_threshold": 20.0,
        "rho_blend": 0.75,
        "pad_length": 128,
        "node_solver_backend": "auto",
        "node_use_firth": True,
        "node_pql_iterations": 3,
        "node_solver_maxiter": 1000,
        "node_max_pql_dim": 512,
        "seed": 123,
        "run_stepwise": True,
        "stepwise_alpha": 0.01,
        "max_origins": 3,
        "node_null_task": "full",
        "observed_summary": None,
        "node_null_input": None,
        "prep_npz": "prep.npz",
        "species_tree": "species.nwk",
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "out_prefix": "out",
        "workers": 2,
        "worker_threads": 1,
        "node_null_shard_index": 0,
        "node_null_n_shards": 1,
        "config": None,
        "write_config_template": None,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_node_scan_config_validation_and_routing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    args = _node_scan_args()
    config = tools._node_scan_config_from_args(args)
    assert config.min_clade_size == 3
    assert config.node_screen_backend == "jax-ridge"
    assert config.node_solver_backend == "auto"
    assert config.node_use_firth is True
    assert config.run_stepwise is True

    tools._validate_node_scan_args(args)
    tools._validate_node_scan_args(
        _node_scan_args(
            node_null_task="apply",
            prep_npz=None,
            species_tree=None,
            gene_tree_glob=None,
            observed_summary="observed.csv",
            node_null_input=["null.csv"],
        )
    )
    with pytest.raises(SystemExit, match="apply requires"):
        tools._validate_node_scan_args(_node_scan_args(node_null_task="apply"))
    with pytest.raises(SystemExit, match="fit requires"):
        tools._validate_node_scan_args(
            _node_scan_args(
                node_null_task="fit", gene_tree_glob=None, gene_tree_list=None
            )
        )

    calls = []

    def fake_apply(**kwargs):
        calls.append(("apply", kwargs))
        return {"summary": "apply.csv"}

    def fake_fit(**kwargs):
        calls.append(("fit", kwargs))
        return {"null": "fit.csv"}

    def fake_fit_nulls(**kwargs):
        calls.append(("fit-nulls", kwargs))
        return {"null": "fit-nulls.csv"}

    def fake_full(**kwargs):
        calls.append(("full", kwargs))
        return {"summary": "full.csv"}

    monkeypatch.setattr(tools, "run_node_scan_apply_shards", fake_apply, raising=False)
    monkeypatch.setattr(tools, "run_node_scan_fit_shard", fake_fit, raising=False)
    monkeypatch.setattr(tools, "run_node_scan", fake_full, raising=False)

    # Patch the imported functions by intercepting the helper's module globals after import.
    import orthoglmm.node_scan as node_scan

    monkeypatch.setattr(node_scan, "run_node_scan_apply_shards", fake_apply)
    monkeypatch.setattr(node_scan, "run_node_scan_fit_shard", fake_fit)
    monkeypatch.setattr(node_scan, "run_node_scan_null_shard", fake_fit_nulls)
    monkeypatch.setattr(node_scan, "run_node_scan", fake_full)

    assert tools._run_node_scan_for_task(
        _node_scan_args(
            node_null_task="apply",
            observed_summary="obs.csv",
            node_null_input=["n.csv"],
        ),
        config,
    ) == {"summary": "apply.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="fit"), config
    ) == {"null": "fit.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="fit-nulls"), config
    ) == {"null": "fit-nulls.csv"}
    assert tools._run_node_scan_for_task(
        _node_scan_args(node_null_task="full"), config
    ) == {"summary": "full.csv"}
    assert [name for name, _ in calls] == ["apply", "fit", "fit-nulls", "full"]

    calls.clear()
    of_root = tmp_path / "Results_Test"
    (of_root / "Resolved_Gene_Trees").mkdir(parents=True)
    (of_root / "Resolved_Gene_Trees" / "OG0001_tree.txt").write_text(
        "(A_a|g1:1,B_b|g2:1);", encoding="utf-8"
    )
    config_path = of_root / "node_scan.toml"
    config_path.write_text(
        f"""
[inputs]
prep_npz = "prep_from_config.npz"
orthofinder_results = "{of_root}"
species_tree = "species.nwk"

[outputs]
outdir = "{of_root / "node_out"}"

[scan]
node_null_task = "fit-nulls"
node_null_perms = 80
run_stepwise = false

[performance]
workers = 3
worker_threads = 1
node_screen_topk = 12
node_solver_backend = "ridge"
node_use_firth = false
node_pql_iterations = 2
node_solver_maxiter = 200
node_max_pql_dim = 128
""",
        encoding="utf-8",
    )
    tools.cmd_node_scan(
        _node_scan_args(
            prep_npz=None,
            gene_tree_glob=None,
            species_tree=None,
            out_prefix=None,
            config=str(config_path),
            run_stepwise=None,
            node_null_task=None,
            node_null_perms=None,
            workers=None,
            worker_threads=None,
            node_screen_topk=None,
            node_solver_backend=None,
            node_use_firth=None,
            node_pql_iterations=None,
            node_solver_maxiter=None,
            node_max_pql_dim=None,
        )
    )
    assert calls[-1][0] == "fit-nulls"
    assert calls[-1][1]["prep_npz"] == "prep_from_config.npz"
    assert calls[-1][1]["gene_tree_glob"].endswith("Resolved_Gene_Trees/OG*_tree.txt")
    assert calls[-1][1]["out_prefix"].endswith("node_out/node_null_0")
    assert calls[-1][1]["workers"] == 3
    assert calls[-1][1]["config"].node_screen_topk == 12
    assert calls[-1][1]["config"].node_solver_backend == "ridge"
    assert calls[-1][1]["config"].node_use_firth is False
    assert calls[-1][1]["config"].node_pql_iterations == 2
    assert calls[-1][1]["config"].node_solver_maxiter == 200
    assert calls[-1][1]["config"].node_max_pql_dim == 128
    assert calls[-1][1]["config"].run_stepwise is False

    calls.clear()
    tools.cmd_node_scan(
        _node_scan_args(
            prep_npz=None,
            gene_tree_glob=None,
            species_tree=None,
            out_prefix=None,
            config=str(config_path),
            dry_run=True,
            run_stepwise=None,
            node_null_task=None,
            node_null_perms=None,
            workers=None,
            worker_threads=None,
            node_screen_topk=None,
            node_solver_backend=None,
            node_use_firth=None,
            node_pql_iterations=None,
            node_solver_maxiter=None,
            node_max_pql_dim=None,
        )
    )
    assert calls == []

    template_path = of_root / "node_template.toml"
    with pytest.raises(SystemExit) as exc:
        tools.cmd_node_scan(
            _node_scan_args(
                prep_npz=None,
                gene_tree_glob=None,
                species_tree=None,
                out_prefix=None,
                write_config_template=str(template_path),
            )
        )
    assert exc.value.code == 0
    assert 'node_null_task = "full"' in template_path.read_text(encoding="utf-8")


def _sequence_triage_args(**overrides):
    values = {
        "prep_npz": "prep.npz",
        "out_csv": "sequence.csv",
        "gene_tree_glob": "*.nwk",
        "gene_tree_list": None,
        "species_tree": "species.nwk",
        "orthogroup_sequences_dir": "seqs",
        "targets_csv": "targets.csv",
        "stem_clades_csv": "stems.csv",
        "count_matrix": "counts.tsv",
        "count_matrix_sep": "\t",
        "min_prevalence": 0.8,
        "length_sd_frac": 0.15,
        "rer_epsilon": 1e-6,
        "relaxed_max_copy": 2,
        "relaxed_max_multicopy_species": 1,
        "relaxed_max_multicopy_fraction": 0.05,
        "disable_count_copy_prefilter": True,
        "strict_single_copy": False,
        "stem_min_clade_size": 3,
        "stem_min_out_size": 10,
        "stem_min_positive_count": 2,
        "stem_min_positive_fraction": 0.5,
        "stem_null_perms": 99,
        "stem_seed": 7,
        "prime_fdr_alpha": 0.05,
        "weak_fdr_alpha": 0.1,
        "config": None,
        "write_config_template": None,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_trait_evolution_and_sequence_triage_argument_plumbing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trait_args = argparse.Namespace(
        tree="tree.nwk",
        phenotype_csv="traits.csv",
        species_column="Species",
        trait_column="Trait",
        out_csv="out.csv",
        out_json="out.json",
        rscript="/usr/bin/Rscript",
    )
    script = Path("diagnostics.R")
    assert tools._trait_evolution_command(
        trait_args, rscript=trait_args.rscript, script_path=script
    ) == [
        "/usr/bin/Rscript",
        "diagnostics.R",
        "--tree",
        "tree.nwk",
        "--phenotype-csv",
        "traits.csv",
        "--species-column",
        "Species",
        "--trait-column",
        "Trait",
        "--out-csv",
        "out.csv",
        "--out-json",
        "out.json",
    ]
    trait_args.out_json = None
    assert "--out-json" not in tools._trait_evolution_command(
        trait_args, rscript=trait_args.rscript, script_path=script
    )

    seq_args = _sequence_triage_args()
    kwargs = tools._sequence_triage_kwargs(seq_args)
    assert set(kwargs) == set(tools._SEQUENCE_TRIAGE_ARG_NAMES)
    assert kwargs["prep_npz"] == "prep.npz"
    assert kwargs["disable_count_copy_prefilter"] is True

    import orthoglmm.sequence_triage as sequence_triage

    calls = []

    def fake_run_sequence_triage(**run_kwargs):
        calls.append(run_kwargs)
        return {"targets": "sequence.csv", "summary": "summary.json"}

    monkeypatch.setattr(
        sequence_triage, "run_sequence_triage", fake_run_sequence_triage
    )
    tools.cmd_flag_sequence_targets(seq_args)

    assert calls == [kwargs]
    out = capsys.readouterr().out
    assert "Wrote sequence triage targets to sequence.csv" in out
    assert "Wrote sequence triage summary to summary.json" in out

    calls.clear()
    strict_args = _sequence_triage_args(
        strict_single_copy=True,
        relaxed_max_copy=2,
        relaxed_max_multicopy_species=2,
        relaxed_max_multicopy_fraction=0.25,
        disable_count_copy_prefilter=True,
    )
    tools.cmd_flag_sequence_targets(strict_args)
    strict_kwargs = tools._sequence_triage_kwargs(strict_args)
    assert calls == [strict_kwargs]
    assert strict_kwargs["relaxed_max_copy"] == 1
    assert strict_kwargs["relaxed_max_multicopy_species"] == 0
    assert strict_kwargs["relaxed_max_multicopy_fraction"] == 0.0
    assert strict_kwargs["disable_count_copy_prefilter"] is False

    calls.clear()
    config_path = tmp_path / "sequence_followup.toml"
    config_path.write_text(
        """
[inputs]
prep_npz = "prep_from_config.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"
orthogroup_sequences_dir = "seqs"

[outputs]
out_csv = "audit.csv"

[orthology]
strict_single_copy = true
relaxed_max_copy = 2
relaxed_max_multicopy_species = 2
disable_count_copy_prefilter = true
""",
        encoding="utf-8",
    )
    config_args = _sequence_triage_args(
        prep_npz=None,
        out_csv=None,
        gene_tree_glob=None,
        species_tree=None,
        orthogroup_sequences_dir=None,
        relaxed_max_copy=None,
        relaxed_max_multicopy_species=None,
        relaxed_max_multicopy_fraction=None,
        disable_count_copy_prefilter=None,
        config=str(config_path),
    )
    tools.cmd_flag_sequence_targets(config_args)
    assert calls[0]["prep_npz"] == "prep_from_config.npz"
    assert calls[0]["gene_tree_glob"] == "trees/*.txt"
    assert calls[0]["out_csv"] == "audit.csv"
    assert calls[0]["relaxed_max_copy"] == 1
    assert calls[0]["relaxed_max_multicopy_species"] == 0
    assert calls[0]["disable_count_copy_prefilter"] is False

    calls.clear()
    of_root = tmp_path / "Results_Test"
    (of_root / "Resolved_Gene_Trees").mkdir(parents=True)
    (of_root / "Orthogroup_Sequences").mkdir()
    (of_root / "Resolved_Gene_Trees" / "OG0001_tree.txt").write_text(
        "(A_a|g1:1,B_b|g2:1);", encoding="utf-8"
    )
    discovery_config = tmp_path / "sequence_discovery.toml"
    discovery_config.write_text(
        f"""
[inputs]
prep_npz = "prep_from_config.npz"
orthofinder_results = "{of_root}"
species_tree = "species.nwk"

[outputs]
outdir = "{tmp_path / "sequence_out"}"
""",
        encoding="utf-8",
    )
    tools.cmd_flag_sequence_targets(
        _sequence_triage_args(
            prep_npz=None,
            out_csv=None,
            gene_tree_glob=None,
            species_tree=None,
            orthogroup_sequences_dir=None,
            targets_csv=None,
            stem_clades_csv=None,
            config=str(discovery_config),
        )
    )
    assert calls[0]["gene_tree_glob"].endswith("Resolved_Gene_Trees/OG*_tree.txt")
    assert calls[0]["orthogroup_sequences_dir"].endswith("Orthogroup_Sequences")
    assert calls[0]["out_csv"].endswith("sequence_out/sequence_triage_audit.csv")
    assert calls[0]["targets_csv"].endswith("sequence_out/sequence_triage_targets.csv")
    assert calls[0]["stem_clades_csv"].endswith(
        "sequence_out/sequence_triage_stem_clades.csv"
    )

    calls.clear()
    dry_run_args = _sequence_triage_args(
        prep_npz=None,
        out_csv=None,
        gene_tree_glob=None,
        species_tree=None,
        orthogroup_sequences_dir=None,
        targets_csv=None,
        stem_clades_csv=None,
        config=str(discovery_config),
        dry_run=True,
    )
    tools.cmd_flag_sequence_targets(dry_run_args)
    assert calls == []
    dry_run_out = capsys.readouterr().out
    assert '"gene_tree_glob"' in dry_run_out
    assert "sequence_triage_targets.csv" in dry_run_out

    template_path = tmp_path / "sequence_template.toml"
    with pytest.raises(SystemExit) as exc:
        tools.cmd_flag_sequence_targets(
            _sequence_triage_args(
                prep_npz=None,
                out_csv=None,
                gene_tree_glob=None,
                species_tree=None,
                orthogroup_sequences_dir=None,
                write_config_template=str(template_path),
            )
        )
    assert exc.value.code == 0
    assert "strict_single_copy = false" in template_path.read_text(encoding="utf-8")

    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="Rscript not found"):
        tools.cmd_trait_evolution(
            argparse.Namespace(**{**trait_args.__dict__, "rscript": None})
        )

    run_calls = []

    def fake_run(cmd, check):
        run_calls.append((cmd, check))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    tools.cmd_trait_evolution(trait_args)

    assert run_calls
    assert run_calls[0][0][:2] == [
        "/usr/bin/Rscript",
        str(
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "trait_evolution_diagnostics.R"
        ),
    ]
    assert run_calls[0][1] is True

    result_json = tmp_path / "OG.json"
    result_json.write_text(json.dumps({"orthogroup_id": "OG1"}), encoding="utf-8")
    fake_summary_module = types.SimpleNamespace(
        summarize=lambda obj, **kwargs: f"{obj['orthogroup_id']} markdown={kwargs['markdown']}"
    )
    monkeypatch.setitem(sys.modules, "summarize_result", fake_summary_module)
    tools.cmd_summarize_og(
        argparse.Namespace(
            json_file=str(result_json),
            alpha=0.05,
            emp_alpha=0.1,
            markdown=True,
            metrics_csv=None,
        )
    )

    assert "OG1 markdown=True" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="Failed to read JSON"):
        tools.cmd_summarize_og(
            argparse.Namespace(
                json_file=str(tmp_path / "missing.json"),
                alpha=0.05,
                emp_alpha=0.1,
                markdown=False,
                metrics_csv=None,
            )
        )
