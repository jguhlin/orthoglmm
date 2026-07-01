from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orthoglmm import tools


def test_node_calibrator_extracts_values_with_explicit_warnings(tmp_path: Path) -> None:
    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps({"node_canary_null": {"zbeta": [0.0, "1.5", "bad", float("inf")]}}),
        encoding="utf-8",
    )
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"node_canary_null": {}}), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")

    with pytest.warns(UserWarning) as warnings:
        values = []
        for path in (valid, missing, invalid):
            values.extend(tools._extract_node_canary_zbeta(path))

    assert values == [0.0, 1.5]
    messages = "\n".join(str(w.message) for w in warnings)
    assert "non-numeric node_canary_null.zbeta[2]" in messages
    assert "non-finite node_canary_null.zbeta[3]" in messages
    assert "missing node_canary_null.zbeta" in messages
    assert "failed to read JSON" in messages


def test_evaluate_null_command_reports_uniform_and_bayes_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary_dir = tmp_path / "null_suite"
    summary_dir.mkdir()
    pd.DataFrame(
        {
            "presence_empirical": [0.01, 0.20, 1.0, -0.1, np.nan],
            "copynumber_empirical": [0.05, 0.50, 0.90, np.inf, 1.2],
            "presence_iso": [0.02, 0.30, 0.70, 1.0, "bad"],
            "presence_bayes": [0.01, 0.2, np.nan, 0.04, 0.9],
            "copynumber_bayes": [0.5, 0.6, 0.7, np.nan, 0.8],
        }
    ).to_csv(summary_dir / "null_suite_summary.csv", index=False)

    tools.cmd_evaluate_null(
        argparse.Namespace(
            summary=summary_dir,
            columns=["presence_empirical", "copynumber_empirical", "missing_col"],
            bins=5,
            alpha=0.05,
        )
    )

    out = capsys.readouterr().out
    assert "Calibration summary" in out
    assert "- presence_empirical: n=3" in out
    assert "- copynumber_empirical: n=3" in out
    assert "- missing_col: [missing column]" in out
    assert "- presence_iso: n=4" in out
    assert "- presence_bayes: n=4, frac" in out
    assert "- copynumber_bayes: n=4, frac" in out

    with pytest.raises(SystemExit, match="Summary CSV not found"):
        tools.cmd_evaluate_null(
            argparse.Namespace(
                summary=tmp_path / "missing.csv",
                columns=["presence_empirical"],
                bins=5,
                alpha=0.05,
            )
        )


def test_tools_main_dispatches_evaluate_null(tmp_path: Path, capsys) -> None:
    summary = tmp_path / "summary.csv"
    pd.DataFrame({"presence_empirical": [0.25, 0.75]}).to_csv(summary, index=False)

    tools.main(
        [
            "evaluate-null",
            "--summary",
            str(summary),
            "--columns",
            "presence_empirical",
            "--bins",
            "2",
        ]
    )

    assert "- presence_empirical: n=2" in capsys.readouterr().out


def test_version_command_reports_package(capsys) -> None:
    tools.main(["version"])
    assert "orthoglmm" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        tools.main(["--version"])
    assert exc.value.code == 0
    assert "orthoglmm" in capsys.readouterr().out


def test_tools_main_dispatches_annotate_pfam(tmp_path: Path, capsys) -> None:
    of_root = tmp_path / "Results"
    (of_root / "Orthogroups").mkdir(parents=True)
    (of_root / "Orthogroups" / "Orthogroups.tsv").write_text(
        "Orthogroup\tA\tB\nOG0001\tA_g1\tB_g1\n", encoding="utf-8"
    )
    results = tmp_path / "stats.csv"
    pd.DataFrame({"orthogroup_id": ["OG0001"], "wald_p": [0.01]}).to_csv(
        results, index=False
    )
    domtblout = tmp_path / "pfam.domtblout"
    domtblout.write_text(
        "Kinase PF00001.1 100 A_g1 - 300 1e-20 80.0 0.0 1 1 1e-22 1e-20 80.0 0.0 1 90 10 100 8 105 0.98 desc\n",
        encoding="utf-8",
    )
    dat = tmp_path / "Pfam-A.hmm.dat"
    dat.write_text(
        "#=GF ID Kinase\n#=GF AC PF00001.1\n#=GF DE Protein kinase domain\n//\n",
        encoding="utf-8",
    )

    tools.main(
        [
            "annotate-pfam",
            "--results",
            str(results),
            "--orthofinder",
            str(of_root),
            "--pfam-domtblout",
            str(domtblout),
            "--pfam-hmm-dat",
            str(dat),
            "--out",
            str(tmp_path / "pfam_out"),
        ]
    )

    out = capsys.readouterr().out
    assert "Wrote Pfam feature_summary" in out
    annotated = pd.read_csv(tmp_path / "pfam_out" / "stats.csv")
    assert annotated["top_pfam_ids"].tolist() == ["Kinase"]


def test_doctor_reports_configs_and_optional_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pipeline_config = tmp_path / "run.toml"
    pipeline_config.write_text(
        """
[inputs]
species_list = "species.txt"
cov_matrix = "cov.txt"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA"]

[gene_data]
count_matrix = "counts.tsv"
""",
        encoding="utf-8",
    )
    sequence_config = tmp_path / "sequence.toml"
    sequence_config.write_text(
        """
[inputs]
prep_npz = "prep.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"
orthogroup_sequences_dir = "seqs"

[outputs]
outdir = "sequence"
""",
        encoding="utf-8",
    )
    node_config = tmp_path / "node.toml"
    node_config.write_text(
        """
[inputs]
prep_npz = "prep.npz"
gene_tree_glob = "trees/*.txt"
species_tree = "species.nwk"

[outputs]
outdir = "nodes"
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/bin/{name}")

    tools.cmd_doctor(
        argparse.Namespace(
            pipeline_config=str(pipeline_config),
            sequence_config=str(sequence_config),
            node_config=str(node_config),
            strict=False,
        )
    )

    out = capsys.readouterr().out
    assert "[OK] python module numpy" in out
    assert "[OK] pipeline config" in out
    assert "[OK] sequence config" in out
    assert "[OK] node config" in out

    bad_sequence_config = tmp_path / "bad_sequence.toml"
    bad_sequence_config.write_text("bad_key = true\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        tools.cmd_doctor(
            argparse.Namespace(
                pipeline_config=None,
                sequence_config=str(bad_sequence_config),
                node_config=None,
                strict=False,
            )
        )
    assert exc.value.code == 1


def test_build_node_calibrator_payload_and_command(tmp_path: Path, capsys) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text(json.dumps({"node_canary_null": {"zbeta": [0.0, 1.0]}}))
    second.write_text(json.dumps({"node_canary_null": {"zbeta": [2.0, 3.0]}}))

    payload = tools._build_node_calibrator_payload(
        str(tmp_path / "*.json"),
        created="2026-05-31T00:00:00",
    )

    assert payload["stat"] == "z_beta"
    assert payload["tail"] == "upper"
    assert payload["source"] == str(tmp_path / "*.json")
    assert payload["created"] == "2026-05-31T00:00:00"
    assert payload["n_points"] == 4
    assert payload["node"]["z"] == sorted(payload["node"]["z"])
    assert all(0.0 <= p <= 1.0 for p in payload["node"]["p"])

    out_path = tmp_path / "node_calibrator.json"
    tools.cmd_build_node_calibrator(
        argparse.Namespace(json_glob=str(tmp_path / "*.json"), out=out_path)
    )
    written = json.loads(out_path.read_text())
    assert written["n_points"] == 4
    assert "Wrote node calibrator" in capsys.readouterr().out


def test_build_node_calibrator_payload_rejects_empty_input(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"node_canary_null": {"zbeta": []}}))

    with pytest.warns(UserWarning, match="empty node_canary_null.zbeta"):
        with pytest.raises(SystemExit, match="No finite zbeta values"):
            tools._build_node_calibrator_payload(str(tmp_path / "*.json"))
