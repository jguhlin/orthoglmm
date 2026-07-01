from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from orthoglmm import node_scan_cli


def _args(**overrides):
    values = {
        "config": None,
        "write_config_template": None,
        "orthofinder_results": None,
        "outdir": None,
        "dry_run": False,
        "prep_npz": None,
        "gene_tree_glob": None,
        "gene_tree_list": None,
        "species_tree": None,
        "out_prefix": None,
        "node_null_task": None,
        "node_null_shard_index": None,
        "node_null_n_shards": None,
        "observed_summary": None,
        "node_null_input": None,
    }
    for name in node_scan_cli.NODE_SCAN_CONFIG_ARG_NAMES:
        values.setdefault(name, None)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_node_scan_template_selects_toml_or_yaml() -> None:
    assert "[inputs]" in node_scan_cli.node_scan_template("node_scan.toml")
    assert "inputs:" in node_scan_cli.node_scan_template("node_scan.yaml")


def test_prepare_node_scan_args_writes_template(tmp_path: Path) -> None:
    template_path = tmp_path / "node_scan.toml"

    with pytest.raises(SystemExit) as exc:
        node_scan_cli.prepare_node_scan_args(
            _args(write_config_template=str(template_path))
        )

    assert exc.value.code == 0
    assert "node_null_task" in template_path.read_text(encoding="utf-8")


def test_prepare_node_scan_args_merges_config_and_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "node_scan.toml"
    config_path.write_text(
        "\n".join(
            [
                "[inputs]",
                'prep_npz = "prep.npz"',
                'species_tree = "species.nwk"',
                'gene_tree_glob = "*.nwk"',
                "[outputs]",
                'outdir = "node_out"',
                "[scan]",
                "run_stepwise = true",
                "node_null_perms = 0",
                "[performance]",
                "workers = 4",
            ]
        ),
        encoding="utf-8",
    )
    args = _args(config=str(config_path), run_stepwise=False)

    node_scan_cli.prepare_node_scan_args(args)

    assert args.prep_npz == "prep.npz"
    assert args.workers == 4
    assert args.worker_threads == 1
    assert args.run_stepwise is True
    assert args.out_prefix == "node_out/node_observed"


def test_prepare_node_scan_args_rejects_unknown_config_key(tmp_path: Path) -> None:
    config_path = tmp_path / "node_scan.toml"
    config_path.write_text("[scan]\nunknown_key = 1\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="Unknown node-scan config keys"):
        node_scan_cli.prepare_node_scan_args(_args(config=str(config_path)))


def test_discover_node_scan_orthofinder_paths_finds_tree_glob(tmp_path: Path) -> None:
    tree_dir = tmp_path / "Resolved_Gene_Trees"
    tree_dir.mkdir()
    (tree_dir / "OG0001_tree.txt").write_text("(A:1,B:1);", encoding="utf-8")
    args = _args(orthofinder_results=str(tmp_path))

    node_scan_cli.discover_node_scan_orthofinder_paths(args)

    assert args.gene_tree_glob == str(tree_dir / "OG*_tree.txt")


def test_discover_node_scan_orthofinder_paths_reports_combined_tree(
    tmp_path: Path,
) -> None:
    tree_dir = tmp_path / "Gene_Trees"
    tree_dir.mkdir()
    (tree_dir / "Gene_Trees.txt").write_text("(A:1,B:1);", encoding="utf-8")

    with pytest.raises(SystemExit, match="combined tree file"):
        node_scan_cli.discover_node_scan_orthofinder_paths(
            _args(orthofinder_results=str(tmp_path))
        )


@pytest.mark.parametrize(
    ("task", "perms", "shard", "expected"),
    [
        ("fit", 200, 3, "node_fit_3"),
        ("fit-nulls", 200, 4, "node_null_4"),
        ("apply", 200, 0, "node_scan_applied"),
        ("full", 0, 0, "node_observed"),
        ("full", 200, 0, "node_scan"),
    ],
)
def test_apply_node_scan_outdir_uses_task_specific_stem(
    task: str,
    perms: int,
    shard: int,
    expected: str,
) -> None:
    args = _args(
        outdir="out",
        node_null_task=task,
        node_null_perms=perms,
        node_null_shard_index=shard,
    )

    node_scan_cli.apply_node_scan_outdir(args)

    assert args.out_prefix == f"out/{expected}"


def test_validate_node_scan_args_checks_apply_and_run_inputs() -> None:
    node_scan_cli.validate_node_scan_args(
        _args(
            node_null_task="apply",
            out_prefix="out",
            observed_summary="observed.csv",
            node_null_input=["null.csv"],
        )
    )
    with pytest.raises(SystemExit, match="apply requires"):
        node_scan_cli.validate_node_scan_args(
            _args(node_null_task="apply", out_prefix="out")
        )
    with pytest.raises(SystemExit, match="fit requires"):
        node_scan_cli.validate_node_scan_args(
            _args(node_null_task="fit", out_prefix="out", prep_npz="prep.npz")
        )
