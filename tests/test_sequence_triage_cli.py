from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from orthoglmm import sequence_triage_cli


def _args(**overrides):
    values = {
        "config": None,
        "write_config_template": None,
        "strict_single_copy": False,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
    }
    for name in sequence_triage_cli.SEQUENCE_TRIAGE_ARG_NAMES:
        values.setdefault(name, None)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_sequence_triage_template_selects_toml_or_yaml() -> None:
    assert "[inputs]" in sequence_triage_cli.sequence_triage_template("seq.toml")
    assert "inputs:" in sequence_triage_cli.sequence_triage_template("seq.yaml")


def test_prepare_sequence_triage_args_writes_template(tmp_path: Path) -> None:
    template_path = tmp_path / "sequence_followup.toml"

    with pytest.raises(SystemExit) as exc:
        sequence_triage_cli.prepare_sequence_triage_args(
            _args(write_config_template=str(template_path))
        )

    assert exc.value.code == 0
    assert "strict_single_copy = false" in template_path.read_text(encoding="utf-8")


def test_prepare_sequence_triage_args_merges_config_defaults_and_strict(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "sequence_followup.toml"
    config_path.write_text(
        "\n".join(
            [
                "[inputs]",
                'prep_npz = "prep.npz"',
                'gene_tree_glob = "trees/*.txt"',
                'species_tree = "species.nwk"',
                'orthogroup_sequences_dir = "seqs"',
                "[outputs]",
                'outdir = "sequence_out"',
                "[orthology]",
                "strict_single_copy = true",
                "disable_count_copy_prefilter = true",
            ]
        ),
        encoding="utf-8",
    )
    args = _args(config=str(config_path), strict_single_copy=False)

    sequence_triage_cli.prepare_sequence_triage_args(args)

    assert args.out_csv == "sequence_out/sequence_triage_audit.csv"
    assert args.targets_csv == "sequence_out/sequence_triage_targets.csv"
    assert args.stem_clades_csv == "sequence_out/sequence_triage_stem_clades.csv"
    assert args.strict_single_copy is True
    assert args.relaxed_max_copy == 1
    assert args.relaxed_max_multicopy_species == 0
    assert args.relaxed_max_multicopy_fraction == 0.0
    assert args.disable_count_copy_prefilter is False
    assert args.matrix_read_batch_size == 20000


def test_prepare_sequence_triage_args_rejects_unknown_config_key(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "bad.toml"
    config_path.write_text("[orthology]\nunknown_key = 1\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="Unknown sequence-triage config keys"):
        sequence_triage_cli.prepare_sequence_triage_args(_args(config=str(config_path)))


def test_discover_sequence_triage_orthofinder_paths_finds_inputs(
    tmp_path: Path,
) -> None:
    tree_dir = tmp_path / "Resolved_Gene_Trees"
    seq_dir = tmp_path / "Orthogroup_Sequences"
    tree_dir.mkdir()
    seq_dir.mkdir()
    (tree_dir / "OG0001_tree.txt").write_text("(A:1,B:1);", encoding="utf-8")
    args = _args(orthofinder_results=str(tmp_path))

    sequence_triage_cli.discover_sequence_triage_orthofinder_paths(args)

    assert args.gene_tree_glob == str(tree_dir / "OG*_tree.txt")
    assert args.orthogroup_sequences_dir == str(seq_dir)


def test_discover_sequence_triage_orthofinder_paths_reports_combined_tree(
    tmp_path: Path,
) -> None:
    tree_dir = tmp_path / "Gene_Trees"
    seq_dir = tmp_path / "Orthogroup_Sequences"
    tree_dir.mkdir()
    seq_dir.mkdir()
    (tree_dir / "Gene_Trees.txt").write_text("(A:1,B:1);", encoding="utf-8")

    with pytest.raises(SystemExit, match="combined tree file"):
        sequence_triage_cli.discover_sequence_triage_orthofinder_paths(
            _args(orthofinder_results=str(tmp_path))
        )


def test_discover_sequence_triage_orthofinder_paths_requires_sequences(
    tmp_path: Path,
) -> None:
    tree_dir = tmp_path / "Resolved_Gene_Trees"
    tree_dir.mkdir()
    (tree_dir / "OG0001_tree.txt").write_text("(A:1,B:1);", encoding="utf-8")

    with pytest.raises(SystemExit, match="Orthogroup_Sequences"):
        sequence_triage_cli.discover_sequence_triage_orthofinder_paths(
            _args(orthofinder_results=str(tmp_path))
        )


def test_prepare_sequence_triage_args_validates_required_inputs() -> None:
    with pytest.raises(SystemExit, match="requires these options"):
        sequence_triage_cli.prepare_sequence_triage_args(_args(gene_tree_glob="*.nwk"))

    with pytest.raises(SystemExit, match="exactly one"):
        sequence_triage_cli.prepare_sequence_triage_args(
            _args(
                prep_npz="prep.npz",
                out_csv="audit.csv",
                species_tree="species.nwk",
                orthogroup_sequences_dir="seqs",
            )
        )
