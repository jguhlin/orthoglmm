"""CLI support for sequence follow-up triage."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from orthoglmm.tools_config import load_config_file


SEQUENCE_TRIAGE_ARG_NAMES = (
    "prep_npz",
    "out_csv",
    "gene_tree_glob",
    "gene_tree_list",
    "species_tree",
    "orthogroup_sequences_dir",
    "targets_csv",
    "stem_clades_csv",
    "count_matrix",
    "count_matrix_cache",
    "count_matrix_sep",
    "matrix_read_batch_size",
    "min_prevalence",
    "length_sd_frac",
    "rer_epsilon",
    "relaxed_max_copy",
    "relaxed_max_multicopy_species",
    "relaxed_max_multicopy_fraction",
    "disable_count_copy_prefilter",
    "stem_min_clade_size",
    "stem_min_out_size",
    "stem_min_positive_count",
    "stem_min_positive_fraction",
    "stem_null_perms",
    "stem_seed",
    "prime_fdr_alpha",
    "weak_fdr_alpha",
)

SEQUENCE_TRIAGE_REQUIRED_ARGS = (
    "prep_npz",
    "out_csv",
    "species_tree",
    "orthogroup_sequences_dir",
)

SEQUENCE_TRIAGE_CONTROL_ARGS = {
    "config",
    "write_config_template",
    "strict_single_copy",
    "orthofinder_results",
    "outdir",
    "dry_run",
}

SEQUENCE_TRIAGE_DEFAULTS = {
    "targets_csv": None,
    "stem_clades_csv": None,
    "count_matrix": None,
    "count_matrix_cache": None,
    "count_matrix_sep": None,
    "matrix_read_batch_size": 20000,
    "min_prevalence": 0.80,
    "length_sd_frac": 0.15,
    "rer_epsilon": 1e-6,
    "relaxed_max_copy": 2,
    "relaxed_max_multicopy_species": 2,
    "relaxed_max_multicopy_fraction": 0.0,
    "disable_count_copy_prefilter": True,
    "stem_min_clade_size": 2,
    "stem_min_out_size": 10,
    "stem_min_positive_count": 2,
    "stem_min_positive_fraction": 0.80,
    "stem_null_perms": 0,
    "stem_seed": 0,
    "prime_fdr_alpha": 0.05,
    "weak_fdr_alpha": 0.10,
}


def sequence_triage_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        name: getattr(args, name, SEQUENCE_TRIAGE_DEFAULTS.get(name))
        for name in SEQUENCE_TRIAGE_ARG_NAMES
    }


def sequence_triage_template(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".toml":
        return """# OrthoGLMM sequence follow-up config.
# Run with:
# pixi run sequence-triage --config sequence_followup.toml

[inputs]
prep_npz = "runs/trait/prep.npz"
orthofinder_results = "Results_May11"
species_tree = "inputs/species_tree.nwk"
count_matrix = "inputs/gene_counts.tsv"

[outputs]
outdir = "sequence_followup"

[orthology]
# Default is near-single-copy and is intended to recover useful candidates
# despite minor annotation or transcript noise. Use strict_single_copy = true
# for a pure 1:1-only funnel.
strict_single_copy = false
relaxed_max_copy = 2
relaxed_max_multicopy_species = 2
disable_count_copy_prefilter = true

[rer]
min_prevalence = 0.80
length_sd_frac = 0.15

[stem]
stem_null_perms = 0

[thresholds]
prime_fdr_alpha = 0.05
weak_fdr_alpha = 0.10
"""
    return """# OrthoGLMM sequence follow-up config.
# Run with:
# pixi run sequence-triage --config sequence_followup.yaml

inputs:
  prep_npz: runs/trait/prep.npz
  orthofinder_results: Results_May11
  species_tree: inputs/species_tree.nwk
  count_matrix: inputs/gene_counts.tsv
outputs:
  outdir: sequence_followup
orthology:
  strict_single_copy: false
  relaxed_max_copy: 2
  relaxed_max_multicopy_species: 2
  disable_count_copy_prefilter: true
rer:
  min_prevalence: 0.80
  length_sd_frac: 0.15
stem:
  stem_null_perms: 0
thresholds:
  prime_fdr_alpha: 0.05
  weak_fdr_alpha: 0.10
"""


def discover_sequence_triage_orthofinder_paths(args: argparse.Namespace) -> None:
    root_value = getattr(args, "orthofinder_results", None)
    if not root_value:
        return
    root = Path(root_value)
    if (
        getattr(args, "gene_tree_glob", None) is None
        and getattr(args, "gene_tree_list", None) is None
    ):
        tree_patterns = [
            root / "Resolved_Gene_Trees" / "OG*_tree.txt",
            root / "Resolved_Gene_Trees" / "*_tree.txt",
            root / "Gene_Trees" / "OG*_tree.txt",
            root / "Gene_Trees" / "*_tree.txt",
        ]
        for pattern in tree_patterns:
            if glob.glob(str(pattern)):
                args.gene_tree_glob = str(pattern)
                break
        if args.gene_tree_glob is None:
            monoliths = [
                root / "Resolved_Gene_Trees" / "Resolved_Gene_Trees.txt",
                root / "Gene_Trees" / "Gene_Trees.txt",
            ]
            found = [str(path) for path in monoliths if path.exists()]
            extra = (
                f" Found combined tree file(s): {found}. Split them into per-OG tree files or pass --gene-tree-list."
                if found
                else ""
            )
            raise SystemExit(
                f"Could not discover per-OG gene trees under --orthofinder-results {root}."
                + extra
            )
    if getattr(args, "orthogroup_sequences_dir", None) is None:
        sequence_dirs = [
            root / "Orthogroup_Sequences",
            root / "Sequences" / "Orthogroup_Sequences",
        ]
        for candidate in sequence_dirs:
            if candidate.exists():
                args.orthogroup_sequences_dir = str(candidate)
                break
        if args.orthogroup_sequences_dir is None:
            raise SystemExit(
                f"Could not discover Orthogroup_Sequences under --orthofinder-results {root}; pass --orthogroup-sequences-dir."
            )


def apply_sequence_triage_outdir(args: argparse.Namespace) -> None:
    outdir_value = getattr(args, "outdir", None)
    if outdir_value is None:
        return
    outdir = Path(outdir_value)
    if getattr(args, "out_csv", None) is None:
        args.out_csv = str(outdir / "sequence_triage_audit.csv")
    if getattr(args, "targets_csv", None) is None:
        args.targets_csv = str(outdir / "sequence_triage_targets.csv")
    if getattr(args, "stem_clades_csv", None) is None:
        args.stem_clades_csv = str(outdir / "sequence_triage_stem_clades.csv")


def resolved_sequence_triage_config(args: argparse.Namespace) -> dict[str, object]:
    keys = sorted(set(SEQUENCE_TRIAGE_ARG_NAMES) | SEQUENCE_TRIAGE_CONTROL_ARGS)
    return {key: getattr(args, key, None) for key in keys}


def prepare_sequence_triage_args(args: argparse.Namespace) -> None:
    if args.write_config_template:
        path = Path(args.write_config_template)
        path.write_text(sequence_triage_template(path), encoding="utf-8")
        raise SystemExit(0)

    if args.config:
        config = load_config_file(args.config)
        allowed = set(SEQUENCE_TRIAGE_ARG_NAMES) | SEQUENCE_TRIAGE_CONTROL_ARGS
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise SystemExit(f"Unknown sequence-triage config keys: {unknown}")
        for name, value in config.items():
            if getattr(args, name, None) is None:
                setattr(args, name, value)
            elif (
                name in {"strict_single_copy", "dry_run"}
                and value
                and not getattr(args, name)
            ):
                setattr(args, name, bool(value))

    discover_sequence_triage_orthofinder_paths(args)
    apply_sequence_triage_outdir(args)

    for name, value in SEQUENCE_TRIAGE_DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

    if args.strict_single_copy:
        args.relaxed_max_copy = 1
        args.relaxed_max_multicopy_species = 0
        args.relaxed_max_multicopy_fraction = 0.0
        args.disable_count_copy_prefilter = False

    missing = [
        name
        for name in SEQUENCE_TRIAGE_REQUIRED_ARGS
        if getattr(args, name, None) is None
    ]
    if missing:
        raise SystemExit(
            "flag-sequence-targets requires these options via CLI or --config: "
            + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        )
    if bool(args.gene_tree_glob) == bool(args.gene_tree_list):
        raise SystemExit(
            "flag-sequence-targets requires exactly one of --gene-tree-glob or --gene-tree-list via CLI or --config"
        )


def cmd_flag_sequence_targets(args: argparse.Namespace) -> None:
    from orthoglmm.sequence_triage import run_sequence_triage

    prepare_sequence_triage_args(args)
    if getattr(args, "dry_run", False):
        print(json.dumps(resolved_sequence_triage_config(args), indent=2, sort_keys=True))
        return
    out = run_sequence_triage(**sequence_triage_kwargs(args))
    for label, path in out.items():
        print(f"Wrote sequence triage {label} to {path}")
