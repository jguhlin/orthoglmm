"""Sequence-evolution triage for external selection-model follow-up targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import glob
import hashlib
import re
import warnings
from typing import Callable, Sequence

import dendropy
import numpy as np
import pandas as pd

from orthoglmm.matrix_store import MatrixStore
from orthoglmm.node_scan import load_prep_npz
from orthoglmm.species_labels import (
    match_species_from_label,
    normalize_species_label,
    strip_species_prefix_from_label,
)
from orthoglmm.statistics import bh_fdr, mannwhitneyu_greater, max_stat_empirical_p


FASTA_EXTENSIONS = (".fa", ".faa", ".fasta", ".fas", ".pep")
RECOMMEND_ORTHOLOGY_FAIL = "ORTHOLOGY_FAIL"
RECOMMEND_ALIGNMENT_RISK = "ALIGNMENT_RISK"
RECOMMEND_INSUFFICIENT_RER = "INSUFFICIENT_RER_DATA"
RECOMMEND_PRIME = "PRIME_SEQUENCE_TARGET"
RECOMMEND_WEAK = "WEAK_SEQUENCE_TARGET"
RECOMMEND_NO_SIGNAL = "NO_RATE_SIGNAL"
SEQUENCE_SIGNAL_ASSAYS = [
    ("terminal_rer", "rer_mannwhitney_p", "rer_fdr"),
    ("path_rer", "path_rer_mannwhitney_p", "path_rer_fdr"),
    ("stem_rer", "stem_scan_p", "stem_scan_fdr"),
]


@dataclass(frozen=True)
class _StemScanConfig:
    min_clade_size: int
    min_out_size: int
    min_positive_count: int
    min_positive_fraction: float
    null_perms: int
    seed: int


@dataclass(frozen=True)
class _StemCandidateContext:
    species_tree: dendropy.Tree
    carrier_species: list[str]
    selected_label_to_species: dict[str, str]
    taxon_by_species: dict[str, object]
    species_to_idx: dict[str, int]
    phenotype_by_species: dict[str, float]
    rer_epsilon: float
    config: _StemScanConfig


@dataclass(frozen=True)
class _StemCandidateResult:
    row: dict
    mask: np.ndarray
    ratio: float


@dataclass(frozen=True)
class _SequenceTriageRunContext:
    prep: dict
    species_tree_obj: dendropy.Tree | None
    species_list: list[str]
    species_terminal_lengths: dict[str, float] | None
    species_path_lengths: dict[str, float] | None
    tree_paths: Sequence[Path]
    count_store: MatrixStore | None
    raw_counts_by_og: dict[str, np.ndarray] | None
    orthogroup_sequences_dir: str | Path | None
    min_prevalence: float
    length_sd_frac: float
    rer_epsilon: float
    relaxed_max_copy: int
    relaxed_max_multicopy_species: int
    relaxed_max_multicopy_fraction: float
    disable_count_copy_prefilter: bool
    stem_min_clade_size: int
    stem_min_out_size: int
    stem_min_positive_count: int
    stem_min_positive_fraction: float
    stem_null_perms: int
    stem_seed: int
    collect_stem_clades: bool


@dataclass(frozen=True)
class _CountMatrixOrthologyFailureRequest:
    og_id: str
    raw_count_vec: np.ndarray
    species_list: Sequence[str]
    min_prevalence: float
    relaxed_max_copy: int = 2
    relaxed_max_multicopy_species: int = 2
    relaxed_max_multicopy_fraction: float = 0.0


def iter_gene_tree_paths(
    *, glob_expr: str | None = None, list_file: str | None = None
) -> list[Path]:
    if list_file:
        return [
            Path(line.strip())
            for line in Path(list_file).read_text().splitlines()
            if line.strip()
        ]
    if glob_expr:
        return [Path(p) for p in sorted(glob.glob(glob_expr))]
    raise ValueError("Provide gene_tree_glob or gene_tree_list")


def _leaf_label(leaf) -> str:
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def load_sequence_gene_tree(path: str | Path) -> dendropy.Tree:
    return dendropy.Tree.get(
        path=str(path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )


def load_species_tree(path: str | Path) -> dendropy.Tree:
    return dendropy.Tree.get(
        path=str(path),
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        rooting="force-rooted",
    )


def species_gene_from_leaf(label: str) -> tuple[str, str]:
    """Return normalized species and transcript-collapsed gene key."""

    raw = (label or "").strip()
    if "|" in raw:
        species_part, gene_part = raw.split("|", 1)
        species = normalize_species_label(species_part)
        gene = gene_part.strip()
    else:
        species = normalize_species_label(raw)
        match = re.search(r"_(g\d+)(?:\.t\d+)?$", raw)
        gene = match.group(1) if match else raw
    gene = re.sub(r"\.t\d+$", "", gene)
    gene = re.sub(r"[_-]t\d+$", "", gene)
    return species, gene


def species_gene_from_leaf_for_species(
    label: str, species_list: Sequence[str]
) -> tuple[str, str]:
    """Return species/gene, matching labels with OrthoFinder suffixes to known species."""

    species, gene = species_gene_from_leaf(label)
    matched = match_species_from_label(label, species_list)
    if matched is not None:
        return matched, gene
    return species, gene


def gene_copy_counts(
    gene_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, int]:
    genes_by_species = {sp: set() for sp in species_list}
    for leaf in gene_tree.leaf_node_iter():
        species, gene = species_gene_from_leaf_for_species(
            _leaf_label(leaf), species_list
        )
        if species in genes_by_species:
            genes_by_species[species].add(gene)
    return {sp: len(genes) for sp, genes in genes_by_species.items()}


def fasta_lengths(path: str | Path) -> dict[str, int]:
    """Parse a FASTA file into sequence lengths keyed by header id."""

    lengths: dict[str, int] = {}
    current_id: str | None = None
    current_len = 0
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    lengths[current_id] = current_len
                current_id = line[1:].strip().split()[0]
                current_len = 0
            else:
                current_len += len(re.sub(r"\s+", "", line))
    if current_id is not None:
        lengths[current_id] = current_len
    return lengths


def sequence_length_for_label(
    label: str,
    sequence_lengths: dict[str, int],
    species_list: Sequence[str] | None = None,
) -> int | None:
    """Return sequence length for exact or OrthoFinder short-code FASTA labels."""

    if label in sequence_lengths:
        return int(sequence_lengths[label])
    if species_list is not None:
        suffix = strip_species_prefix_from_label(label, species_list)
        if suffix and suffix in sequence_lengths:
            return int(sequence_lengths[suffix])
    if "|" not in label:
        return None
    prefix, gene = label.split("|", 1)
    if "_" in prefix:
        short_label = f"{prefix.rsplit('_', 1)[-1]}|{gene}"
        if short_label in sequence_lengths:
            return int(sequence_lengths[short_label])
    return None


def orthogroup_sequence_path(
    orthogroup_sequences_dir: str | Path | None, og_id: str
) -> Path | None:
    if orthogroup_sequences_dir is None:
        return None
    root = Path(orthogroup_sequences_dir)
    for ext in FASTA_EXTENSIONS:
        for name in (f"{og_id}{ext}", f"{og_id}_sequences{ext}"):
            candidate = root / name
            if candidate.exists():
                return candidate
    matches: list[Path] = []
    for ext in FASTA_EXTENSIONS:
        matches.extend(root.glob(f"{og_id}*{ext}"))
    return sorted(matches)[0] if matches else None


def representative_lengths_by_species(
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    sequence_lengths: dict[str, int] | None,
    *,
    relaxed_max_copy: int = 2,
) -> dict[str, int]:
    """Return one representative protein length per present species."""

    seq_lengths = sequence_lengths or {}
    by_species_gene = _labels_by_species_gene(gene_tree, species_list)

    out, single_copy_lengths = _single_copy_representative_lengths(
        by_species_gene, seq_lengths, species_list
    )
    reference_length = _reference_length(single_copy_lengths)
    for sp, genes in by_species_gene.items():
        if sp in out or not genes or len(genes) > int(relaxed_max_copy):
            continue
        length = _relaxed_multicopy_representative_length(
            genes, seq_lengths, species_list, reference_length
        )
        if length is not None:
            out[sp] = length
    return out


def _single_copy_representative_lengths(
    by_species_gene: dict[str, dict[str, list[str]]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
) -> tuple[dict[str, int], list[int]]:
    out: dict[str, int] = {}
    lengths: list[int] = []
    for sp, genes in by_species_gene.items():
        length = _single_copy_representative_length(
            genes, seq_lengths, species_list
        )
        if length is None:
            continue
        out[sp] = length
        lengths.append(length)
    return out, lengths


def _single_copy_representative_length(
    genes: dict[str, list[str]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
) -> int | None:
    if len(genes) != 1:
        return None
    label = _best_label_by_length(next(iter(genes.values())), seq_lengths, species_list)
    length = sequence_length_for_label(label, seq_lengths, species_list)
    return int(length) if length is not None else None


def _relaxed_multicopy_representative_length(
    genes: dict[str, list[str]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
    reference_length: float,
) -> int | None:
    candidates = [
        _label_length_candidate(labels, seq_lengths, species_list, reference_length)
        for labels in genes.values()
    ]
    finite_candidates = [candidate for candidate in candidates if candidate is not None]
    if not finite_candidates:
        return None
    _, neg_length, _label = sorted(finite_candidates)[0]
    return -int(neg_length)


def _label_length_candidate(
    labels: Sequence[str],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
    reference_length: float,
) -> tuple[float, int, str] | None:
    label = _best_label_by_length(labels, seq_lengths, species_list)
    length = sequence_length_for_label(label, seq_lengths, species_list)
    if length is None:
        return None
    length_int = int(length)
    distance = _representative_length_distance(length_int, reference_length)
    return distance, -length_int, label


def _labels_by_species_gene(
    gene_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {sp: {} for sp in species_list}
    for leaf in gene_tree.leaf_node_iter():
        label = _leaf_label(leaf)
        species, gene = species_gene_from_leaf_for_species(label, species_list)
        if species in out:
            out[species].setdefault(gene, []).append(label)
    return out


def _best_label_by_length(
    labels: Sequence[str],
    sequence_lengths: dict[str, int],
    species_list: Sequence[str],
) -> str:
    return _best_item_by_length(
        labels,
        sequence_lengths,
        species_list,
        label_fn=lambda item: item,
    )


def _best_item_by_length(
    items: Sequence,
    sequence_lengths: dict[str, int],
    species_list: Sequence[str],
    *,
    label_fn,
):
    return sorted(
        items,
        key=lambda item: _length_sort_key(
            label_fn(item), sequence_lengths, species_list
        ),
    )[0]


def _length_sort_key(
    label: str,
    sequence_lengths: dict[str, int],
    species_list: Sequence[str],
) -> tuple[int, str]:
    length = sequence_length_for_label(label, sequence_lengths, species_list)
    return (-(length or -1), label)


def _representative_length_distance(length: int, reference_length: float) -> float:
    if np.isfinite(reference_length):
        return abs(float(length) - reference_length)
    return -float(length)


def _representative_gene_leaf_map(
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    sequence_lengths: dict[str, int] | None = None,
    *,
    relaxed_max_copy: int = 2,
) -> dict[str, object] | None:
    seq_lengths = sequence_lengths or {}
    by_species_gene = _leaves_by_species_gene(gene_tree, species_list)
    present = _present_species_genes(by_species_gene, relaxed_max_copy)
    if present is None:
        return None

    out, single_copy_lengths = _single_copy_representative_leaves(
        present, seq_lengths, species_list
    )
    reference_length = _reference_length(single_copy_lengths)
    for sp, genes in present.items():
        if sp in out:
            continue
        leaf = _relaxed_multicopy_representative_leaf(
            genes, seq_lengths, species_list, reference_length
        )
        if leaf is not None:
            out[sp] = leaf
    return out


def _present_species_genes(
    by_species_gene: dict[str, dict[str, list[object]]], relaxed_max_copy: int
) -> dict[str, dict[str, list[object]]] | None:
    present = {sp: genes for sp, genes in by_species_gene.items() if genes}
    if not present:
        return None
    max_copy = int(relaxed_max_copy)
    if any(len(genes) > max_copy for genes in present.values()):
        return None
    return present


def _single_copy_representative_leaves(
    present: dict[str, dict[str, list[object]]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
) -> tuple[dict[str, object], list[int]]:
    out: dict[str, object] = {}
    lengths: list[int] = []
    for sp, genes in present.items():
        leaf = _single_copy_representative_leaf(genes, seq_lengths, species_list)
        if leaf is None:
            continue
        out[sp] = leaf
        length = sequence_length_for_label(_leaf_label(leaf), seq_lengths, species_list)
        if length is not None:
            lengths.append(int(length))
    return out, lengths


def _single_copy_representative_leaf(
    genes: dict[str, list[object]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
) -> object | None:
    if len(genes) != 1:
        return None
    return _best_leaf_by_length(next(iter(genes.values())), seq_lengths, species_list)


def _reference_length(lengths: Sequence[int]) -> float:
    return float(np.median(lengths)) if lengths else float("nan")


def _relaxed_multicopy_representative_leaf(
    genes: dict[str, list[object]],
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
    reference_length: float,
) -> object | None:
    candidates = [
        _leaf_candidate_score(
            _best_leaf_by_length(leaves, seq_lengths, species_list),
            seq_lengths,
            species_list,
            reference_length,
        )
        for leaves in genes.values()
    ]
    return sorted(candidates)[0][3] if candidates else None


def _leaf_candidate_score(
    leaf: object,
    seq_lengths: dict[str, int],
    species_list: Sequence[str],
    reference_length: float,
) -> tuple[float, int, str, object]:
    label = _leaf_label(leaf)
    length = sequence_length_for_label(label, seq_lengths, species_list)
    if length is None:
        distance = 0.0 if not np.isfinite(reference_length) else float("inf")
        return distance, 0, label, leaf
    length_int = int(length)
    distance = _representative_length_distance(length_int, reference_length)
    return distance, -length_int, label, leaf


def _leaves_by_species_gene(
    gene_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, dict[str, list[object]]]:
    out: dict[str, dict[str, list[object]]] = {sp: {} for sp in species_list}
    for leaf in gene_tree.leaf_node_iter():
        label = _leaf_label(leaf)
        species, gene = species_gene_from_leaf_for_species(label, species_list)
        if species in out:
            out[species].setdefault(gene, []).append(leaf)
    return out


def _best_leaf_by_length(
    leaves: Sequence[object],
    sequence_lengths: dict[str, int],
    species_list: Sequence[str],
) -> object:
    return _best_item_by_length(
        leaves,
        sequence_lengths,
        species_list,
        label_fn=_leaf_label,
    )


def _representative_single_gene_leaf_map(
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    sequence_lengths: dict[str, int] | None = None,
) -> dict[str, object] | None:
    return _representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=1,
    )


def _terminal_branch_lengths(leaf_map: dict[str, object]) -> dict[str, float]:
    return {sp: _finite_edge_length(leaf) for sp, leaf in leaf_map.items()}


def species_terminal_branch_lengths(
    species_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, float]:
    return _species_leaf_length_map(species_tree, species_list, _finite_edge_length)


def _root_to_tip_length(node: object) -> float:
    total = 0.0
    current = node
    while current is not None:
        length = _edge_length_value(current)
        if length is not None:
            length_float = _finite_float_or_nan(length)
            if not np.isfinite(length_float):
                return float("nan")
            total += length_float
        current = getattr(current, "parent_node", None)
    return float(total)


def _edge_length_value(node: object) -> object | None:
    return getattr(getattr(node, "edge", None), "length", None)


def _finite_edge_length(node: object) -> float:
    return _finite_float_or_nan(_edge_length_value(node))


def _finite_float_or_nan(value: object) -> float:
    if value is None:
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def species_root_to_tip_lengths(
    species_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, float]:
    return _species_leaf_length_map(species_tree, species_list, _root_to_tip_length)


def _species_leaf_length_map(
    species_tree: dendropy.Tree,
    species_list: Sequence[str],
    length_fn: Callable[[object], float],
) -> dict[str, float]:
    species_set = set(species_list)
    out = {sp: float("nan") for sp in species_list}
    for leaf in species_tree.leaf_node_iter():
        label = normalize_species_label(_leaf_label(leaf))
        if label in species_set:
            out[label] = length_fn(leaf)
    return out


def _species_taxon_map(
    species_tree: dendropy.Tree, species_list: Sequence[str]
) -> dict[str, object]:
    species_set = set(species_list)
    out: dict[str, object] = {}
    for taxon in species_tree.taxon_namespace:
        label = (
            normalize_species_label(str(taxon.label)) if taxon.label is not None else ""
        )
        if label in species_set:
            out[label] = taxon
    return out


def _species_mrca_stem_length(
    species_tree: dendropy.Tree,
    taxon_by_species: dict[str, object],
    species: Sequence[str],
) -> float:
    taxa = [taxon_by_species.get(sp) for sp in species]
    if any(taxon is None for taxon in taxa):
        return float("nan")
    try:
        node = species_tree.mrca(taxa=taxa)
    except (AttributeError, LookupError, RuntimeError, ValueError) as exc:
        species_label = ",".join(str(sp) for sp in species)
        warnings.warn(
            "Could not resolve species MRCA for "
            f"{species_label}; emitting NaN stem length: "
            f"{type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    return _finite_edge_length(node)


def _raw_copy_metadata(
    raw_count_vec: np.ndarray | None, n_species: int
) -> tuple[float, float, bool]:
    if raw_count_vec is None:
        return float("nan"), float("nan"), False
    raw = np.asarray(raw_count_vec, dtype=float).reshape(-1)
    if raw.shape[0] != n_species:
        return float("nan"), float("nan"), False
    raw_mean = float(np.nanmean(raw))
    raw_var = float(np.nanvar(raw))
    return raw_mean, raw_var, bool(np.all(raw > 0.0) and raw_var == 0.0)


def _multicopy_species_label(species_list: Sequence[str], count_vec: np.ndarray) -> str:
    counts = np.asarray(count_vec, dtype=float).reshape(-1)
    return ";".join(
        str(sp)
        for sp, count in zip(species_list, counts, strict=False)
        if np.isfinite(count) and count > 1.0
    )


def _allowed_multicopy_species(
    n_species: int,
    *,
    relaxed_max_multicopy_species: int,
    relaxed_max_multicopy_fraction: float,
) -> int:
    by_fraction = int(
        np.floor(float(relaxed_max_multicopy_fraction) * max(int(n_species), 0))
    )
    return max(int(relaxed_max_multicopy_species), by_fraction, 0)


def _orthology_pass_state(
    count_vec: np.ndarray,
    *,
    min_prevalence: float,
    relaxed_max_copy: int,
    relaxed_max_multicopy_species: int,
    relaxed_max_multicopy_fraction: float,
) -> dict[str, float | bool | int]:
    counts = np.asarray(count_vec, dtype=float).reshape(-1)
    n_species = int(counts.size)
    n_species_with_gene = int(np.sum(counts > 0.0))
    prevalence = (
        float(n_species_with_gene / n_species) if n_species > 0 else float("nan")
    )
    max_copy = int(np.nanmax(counts)) if counts.size else 0
    n_multicopy_species = int(np.sum(counts > 1.0))
    allowed_multicopy = _allowed_multicopy_species(
        n_species,
        relaxed_max_multicopy_species=relaxed_max_multicopy_species,
        relaxed_max_multicopy_fraction=relaxed_max_multicopy_fraction,
    )
    strict_pass, relaxed_pass, orthology_pass = _orthology_filter_flags(
        prevalence=prevalence,
        min_prevalence=min_prevalence,
        max_copy=max_copy,
        relaxed_max_copy=relaxed_max_copy,
        n_multicopy_species=n_multicopy_species,
        allowed_multicopy=allowed_multicopy,
    )
    return {
        "n_species_total": n_species,
        "n_species_with_gene": n_species_with_gene,
        "prevalence": prevalence,
        "max_copy": max_copy,
        "n_multicopy_species": n_multicopy_species,
        "allowed_multicopy_species": allowed_multicopy,
        "strict_orthology_filter_pass": strict_pass,
        "relaxed_orthology_filter_pass": relaxed_pass,
        "orthology_filter_pass": orthology_pass,
        "relaxed_orthology_flag": bool(orthology_pass and not strict_pass),
    }


def _orthology_filter_flags(
    *,
    prevalence: float,
    min_prevalence: float,
    max_copy: int,
    relaxed_max_copy: int,
    n_multicopy_species: int,
    allowed_multicopy: int,
) -> tuple[bool, bool, bool]:
    prevalence_pass = bool(
        np.isfinite(prevalence) and prevalence >= float(min_prevalence)
    )
    strict_pass = bool(prevalence_pass and max_copy <= 1)
    relaxed_pass = bool(
        prevalence_pass
        and max_copy <= int(relaxed_max_copy)
        and n_multicopy_species <= allowed_multicopy
    )
    orthology_pass = bool(strict_pass or relaxed_pass)
    return strict_pass, relaxed_pass, orthology_pass


def _count_matrix_orthology_failure_row(
    request: _CountMatrixOrthologyFailureRequest,
) -> dict | None:
    raw = np.asarray(request.raw_count_vec, dtype=float).reshape(-1)
    if raw.shape[0] != len(request.species_list):
        return None
    state = _orthology_pass_state(
        raw,
        min_prevalence=request.min_prevalence,
        relaxed_max_copy=request.relaxed_max_copy,
        relaxed_max_multicopy_species=request.relaxed_max_multicopy_species,
        relaxed_max_multicopy_fraction=request.relaxed_max_multicopy_fraction,
    )
    if bool(state["orthology_filter_pass"]):
        return None
    n_species = int(state["n_species_total"])
    return {
        **_count_matrix_failure_orthology_fields(request, raw, state, n_species),
        **_missing_alignment_fields(),
        **_missing_sequence_signal_fields(),
        **_empty_stem_summary(),
        **_count_matrix_failure_recommendation_fields(),
    }


def _count_matrix_failure_orthology_fields(
    request: _CountMatrixOrthologyFailureRequest,
    raw: np.ndarray,
    state: dict[str, float | bool | int],
    n_species: int,
) -> dict:
    raw_mean_copy, raw_var_copy, raw_constant_nonzero = _raw_copy_metadata(
        raw, n_species
    )
    return {
        "orthogroup_id": request.og_id,
        "orthology_filter_pass": False,
        "strict_orthology_filter_pass": bool(state["strict_orthology_filter_pass"]),
        "relaxed_orthology_filter_pass": bool(state["relaxed_orthology_filter_pass"]),
        "relaxed_orthology_flag": bool(state["relaxed_orthology_flag"]),
        "n_multicopy_species": int(state["n_multicopy_species"]),
        "allowed_multicopy_species": int(state["allowed_multicopy_species"]),
        "multicopy_species": _multicopy_species_label(request.species_list, raw),
        "one_to_one_gene_copy_flag": bool(np.all(raw == 1.0)),
        "constant_nonzero_copy_flag": bool(np.all(raw > 0.0) and np.nanvar(raw) == 0.0),
        "max_gene_copy": int(state["max_copy"]),
        "prevalence": float(state["prevalence"]),
        "mean_gene_copy": float(np.nanmean(raw)) if raw.size else float("nan"),
        "var_gene_copy": float(np.nanvar(raw)) if raw.size else float("nan"),
        "raw_mean_copy": raw_mean_copy,
        "raw_var_copy": raw_var_copy,
        "raw_constant_nonzero_copy_flag": raw_constant_nonzero,
        "n_species_total": n_species,
        "n_species_with_gene": int(state["n_species_with_gene"]),
    }


def _missing_alignment_fields() -> dict:
    return {
        "sequence_fasta": "",
        "length_sd_pass": False,
        "median_aa_length": float("nan"),
        "length_sd": float("nan"),
        "length_sd_fraction": float("nan"),
        "n_lengths": 0,
    }


def _missing_sequence_signal_fields() -> dict:
    return {
        "rer_mannwhitney_u": float("nan"),
        "rer_mannwhitney_p": float("nan"),
        "rer_fdr": float("nan"),
        "rer_n_positive": 0,
        "rer_n_negative": 0,
        "median_rer_positive": float("nan"),
        "median_rer_negative": float("nan"),
        "path_rer_mannwhitney_u": float("nan"),
        "path_rer_mannwhitney_p": float("nan"),
        "path_rer_fdr": float("nan"),
        "path_rer_n_positive": 0,
        "path_rer_n_negative": 0,
        "median_path_rer_positive": float("nan"),
        "median_path_rer_negative": float("nan"),
        "sequence_signal_assays": "",
        "best_sequence_signal_fdr": float("nan"),
    }


def _count_matrix_failure_recommendation_fields() -> dict:
    return {
        "accelerated_rate_flag": False,
        "terminal_branch_mwu_p": float("nan"),
        "topology_convergence_flag": False,
        "lambda_species": float("nan"),
        "lambda_gene": float("nan"),
        "sequence_triage_flag": False,
        "recommendation": RECOMMEND_ORTHOLOGY_FAIL,
        "diagnostics": "orthology_filter_failed_count_matrix_prefilter",
    }


def _alignment_metrics(
    *,
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_frac: float,
    relaxed_max_copy: int,
    diagnostics: list[str],
) -> tuple[bool, float, float, float, int]:
    if sequence_lengths is None:
        diagnostics.append("alignment_skipped_missing_fasta")
        return False, float("nan"), float("nan"), float("nan"), 0
    if not orthology_pass:
        diagnostics.append("alignment_skipped_orthology_filter_failed")
        return False, float("nan"), float("nan"), float("nan"), 0
    lengths_by_species = representative_lengths_by_species(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    lengths = np.array(list(lengths_by_species.values()), dtype=float)
    lengths = lengths[np.isfinite(lengths) & (lengths > 0.0)]
    if lengths.size == 0:
        diagnostics.append("alignment_skipped_no_matched_sequences")
        return False, float("nan"), float("nan"), float("nan"), 0
    median = float(np.median(lengths))
    sd = float(np.std(lengths, ddof=0))
    sd_frac = float(sd / median) if median > 0.0 else float("nan")
    passed = bool(np.isfinite(sd_frac) and sd_frac < float(length_sd_frac))
    if not passed:
        diagnostics.append("alignment_length_sd_failed")
    return passed, median, sd, sd_frac, int(lengths.size)


def _rer_test(
    *,
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    species_terminal_lengths: dict[str, float] | None,
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_pass: bool,
    relaxed_max_copy: int,
    rer_epsilon: float,
    diagnostics: list[str],
) -> tuple[float, float, int, int, float, float]:
    return _branch_rer_test(
        gene_tree=gene_tree,
        species_list=species_list,
        phenotype=phenotype,
        species_lengths=species_terminal_lengths,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        diagnostics=diagnostics,
        assay_name="rer",
        negative_diag="rer_skipped_negative_terminal_branch_lengths",
        gene_length_mode="terminal",
    )


def _branch_rer_test(
    *,
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    species_lengths: dict[str, float] | None,
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_pass: bool,
    relaxed_max_copy: int,
    rer_epsilon: float,
    diagnostics: list[str],
    assay_name: str,
    negative_diag: str,
    gene_length_mode: str,
) -> tuple[float, float, int, int, float, float]:
    skip_reason = _branch_rer_skip_reason(
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        species_lengths=species_lengths,
        assay_name=assay_name,
    )
    if skip_reason is not None:
        diagnostics.append(skip_reason)
        return _empty_branch_rer_result()

    leaf_map = _representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if leaf_map is None:
        diagnostics.append(f"{assay_name}_skipped_multicopy_or_no_present_species")
        return _empty_branch_rer_result()

    gene_lengths = _gene_lengths_for_mode(leaf_map, gene_length_mode)
    rer, y_arr, n_invalid_branch_lengths = _branch_rer_samples(
        gene_lengths=gene_lengths,
        species_lengths=species_lengths or {},
        species_list=species_list,
        phenotype=phenotype,
        rer_epsilon=rer_epsilon,
    )
    if n_invalid_branch_lengths:
        diagnostics.append(f"{negative_diag}:{n_invalid_branch_lengths}")

    result = mannwhitneyu_greater(rer[y_arr == 1.0], rer[y_arr == 0.0])
    if not np.isfinite(float(result["p"])):
        diagnostics.append(f"{assay_name}_skipped_missing_trait_classes")
    return _branch_rer_result_tuple(result)


def _empty_branch_rer_result() -> tuple[float, float, int, int, float, float]:
    return float("nan"), float("nan"), 0, 0, float("nan"), float("nan")


def _branch_rer_skip_reason(
    *,
    orthology_pass: bool,
    length_sd_pass: bool,
    species_lengths: dict[str, float] | None,
    assay_name: str,
) -> str | None:
    if not orthology_pass:
        return f"{assay_name}_skipped_orthology_filter_failed"
    if not length_sd_pass:
        return f"{assay_name}_skipped_alignment_filter_failed"
    if species_lengths is None:
        return f"{assay_name}_skipped_missing_species_tree"
    return None


def _gene_lengths_for_mode(
    leaf_map: dict[str, object], gene_length_mode: str
) -> dict[str, float]:
    if gene_length_mode == "terminal":
        return _terminal_branch_lengths(leaf_map)
    if gene_length_mode == "root_to_tip":
        return {sp: _root_to_tip_length(leaf) for sp, leaf in leaf_map.items()}
    raise ValueError(f"Unsupported gene_length_mode: {gene_length_mode}")


def _branch_rer_samples(
    *,
    gene_lengths: dict[str, float],
    species_lengths: dict[str, float],
    species_list: Sequence[str],
    phenotype: np.ndarray,
    rer_epsilon: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    species_to_idx = {sp: i for i, sp in enumerate(species_list)}
    rer_values: list[float] = []
    trait_values: list[float] = []
    n_invalid_branch_lengths = 0
    for sp, gene_length in gene_lengths.items():
        sample, invalid_branch = _branch_rer_sample(
            sp=sp,
            gene_length=gene_length,
            species_lengths=species_lengths,
            species_to_idx=species_to_idx,
            phenotype=phenotype,
            rer_epsilon=rer_epsilon,
        )
        if invalid_branch:
            n_invalid_branch_lengths += 1
        elif sample is not None:
            rer_value, trait_value = sample
            rer_values.append(rer_value)
            trait_values.append(trait_value)
    return (
        np.array(rer_values, dtype=float),
        np.array(trait_values, dtype=float),
        n_invalid_branch_lengths,
    )


def _branch_rer_sample(
    *,
    sp: str,
    gene_length: float,
    species_lengths: dict[str, float],
    species_to_idx: dict[str, int],
    phenotype: np.ndarray,
    rer_epsilon: float,
) -> tuple[tuple[float, float] | None, bool]:
    species_length = species_lengths.get(sp, float("nan"))
    if not (np.isfinite(gene_length) and np.isfinite(species_length)):
        return None, False
    if gene_length < 0.0 or species_length < 0.0:
        return None, True
    idx = species_to_idx.get(sp)
    if idx is None:
        return None, False
    y = float(phenotype[idx])
    if not np.isfinite(y):
        return None, False
    return (float(gene_length / (species_length + float(rer_epsilon))), y), False


def _branch_rer_result_tuple(
    result: dict[str, float | int],
) -> tuple[float, float, int, int, float, float]:
    return (
        float(result["u"]),
        float(result["p"]),
        int(result["n_x"]),
        int(result["n_y"]),
        float(result["median_x"]),
        float(result["median_y"]),
    )


def _path_rer_test(
    *,
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    species_path_lengths: dict[str, float] | None,
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_pass: bool,
    relaxed_max_copy: int,
    rer_epsilon: float,
    diagnostics: list[str],
) -> tuple[float, float, int, int, float, float]:
    return _branch_rer_test(
        gene_tree=gene_tree,
        species_list=species_list,
        phenotype=phenotype,
        species_lengths=species_path_lengths,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        diagnostics=diagnostics,
        assay_name="path_rer",
        negative_diag="path_rer_skipped_negative_path_lengths",
        gene_length_mode="root_to_tip",
    )


def _stable_seed(label: str, seed: int) -> int:
    label_seed = int.from_bytes(
        hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little"
    )
    return int(seed) ^ label_seed


def _empty_stem_summary() -> dict[str, float | int | str]:
    return {
        "stem_best_ratio": float("nan"),
        "stem_best_gene_edge": float("nan"),
        "stem_best_species_edge": float("nan"),
        "stem_best_n_in": 0,
        "stem_best_p_in": 0,
        "stem_best_positive_fraction": float("nan"),
        "stem_best_species": "",
        "stem_scan_p": float("nan"),
        "stem_scan_fdr": float("nan"),
        "stem_scan_p_method": "not_run",
        "stem_null_perms": 0,
        "stem_n_candidates": 0,
        "stem_n_enriched": 0,
    }


def _stem_candidate_rows(
    *,
    gene_tree: dendropy.Tree,
    species_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    relaxed_max_copy: int,
    rer_epsilon: float,
    config: _StemScanConfig,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    leaf_map = _representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if leaf_map is None:
        return [], np.zeros((0,), dtype=float), np.zeros((0, 0), dtype=bool)

    context = _stem_candidate_context(
        species_tree=species_tree,
        species_list=species_list,
        phenotype=phenotype,
        leaf_map=leaf_map,
        rer_epsilon=rer_epsilon,
        config=config,
    )
    rows: list[dict] = []
    masks: list[np.ndarray] = []
    ratios: list[float] = []
    node_id = 0
    for node in gene_tree.postorder_node_iter():
        if node.is_leaf():
            continue
        node_id += 1
        candidate = _stem_candidate_for_node(node, node_id, context)
        if candidate is None:
            continue
        rows.append(candidate.row)
        masks.append(candidate.mask)
        ratios.append(candidate.ratio)

    if not rows:
        return (
            [],
            np.zeros((0,), dtype=float),
            np.zeros((len(context.carrier_species), 0), dtype=bool),
        )
    return rows, np.array(ratios, dtype=float), np.column_stack(masks)


def _stem_candidate_context(
    *,
    species_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    leaf_map: dict[str, object],
    rer_epsilon: float,
    config: _StemScanConfig,
) -> _StemCandidateContext:
    carrier_species = [sp for sp in species_list if sp in leaf_map]
    return _StemCandidateContext(
        species_tree=species_tree,
        carrier_species=carrier_species,
        selected_label_to_species={
            _leaf_label(leaf): sp for sp, leaf in leaf_map.items()
        },
        taxon_by_species=_species_taxon_map(species_tree, carrier_species),
        species_to_idx={sp: i for i, sp in enumerate(carrier_species)},
        phenotype_by_species={
            sp: float(phenotype[species_list.index(sp)]) for sp in carrier_species
        },
        rer_epsilon=rer_epsilon,
        config=config,
    )


def _stem_candidate_for_node(
    node: object, node_id: int, context: _StemCandidateContext
) -> _StemCandidateResult | None:
    desc = _selected_descendant_species(node, context.selected_label_to_species)
    n_out = len(context.carrier_species) - len(desc)
    if not _stem_candidate_size_passes(desc, n_out, context.config):
        return None
    gene_edge_float = _finite_edge_length(node)
    species_edge = _species_mrca_stem_length(
        context.species_tree, context.taxon_by_species, desc
    )
    if not _valid_stem_edges(gene_edge_float, species_edge):
        return None
    p_in, p_out, positive_fraction, out_fraction = _stem_trait_fractions(
        desc, context.carrier_species, context.phenotype_by_species
    )
    ratio = float(gene_edge_float / (species_edge + float(context.rer_epsilon)))
    row = _stem_candidate_record(
        node_id=node_id,
        desc=desc,
        n_out=n_out,
        p_in=p_in,
        p_out=p_out,
        positive_fraction=positive_fraction,
        out_fraction=out_fraction,
        config=context.config,
        gene_edge_float=gene_edge_float,
        species_edge=species_edge,
        ratio=ratio,
    )
    mask = _species_mask(desc, len(context.carrier_species), context.species_to_idx)
    return _StemCandidateResult(row=row, mask=mask, ratio=ratio)


def _stem_candidate_size_passes(
    desc: Sequence[str], n_out: int, config: _StemScanConfig
) -> bool:
    return len(desc) >= int(config.min_clade_size) and n_out >= int(config.min_out_size)


def _valid_stem_edges(gene_edge: float, species_edge: float) -> bool:
    return (
        np.isfinite(gene_edge)
        and np.isfinite(species_edge)
        and gene_edge >= 0.0
        and species_edge >= 0.0
    )


def _selected_descendant_species(
    node: object, selected_label_to_species: dict[str, str]
) -> list[str]:
    return sorted(
        {
            selected_label_to_species[label]
            for leaf in node.leaf_iter()
            if (label := _leaf_label(leaf)) in selected_label_to_species
        }
    )


def _species_mask(
    species: Sequence[str], n_species: int, species_to_idx: dict[str, int]
) -> np.ndarray:
    mask = np.zeros(n_species, dtype=bool)
    for sp in species:
        mask[species_to_idx[sp]] = True
    return mask


def _stem_trait_fractions(
    desc: Sequence[str],
    carrier_species: Sequence[str],
    phenotype_by_species: dict[str, float],
) -> tuple[int, int, float, float]:
    desc_set = set(desc)
    y_in = np.array([phenotype_by_species[sp] for sp in desc], dtype=float)
    y_out = np.array(
        [phenotype_by_species[sp] for sp in carrier_species if sp not in desc_set],
        dtype=float,
    )
    p_in = int(np.sum(y_in == 1.0))
    p_out = int(np.sum(y_out == 1.0))
    n_in = len(desc)
    n_out = len(carrier_species) - n_in
    positive_fraction = float(p_in / n_in) if n_in else float("nan")
    out_fraction = float(p_out / n_out) if n_out else float("nan")
    return p_in, p_out, positive_fraction, out_fraction


def _stem_candidate_record(
    *,
    node_id: int,
    desc: Sequence[str],
    n_out: int,
    p_in: int,
    p_out: int,
    positive_fraction: float,
    out_fraction: float,
    config: _StemScanConfig,
    gene_edge_float: float,
    species_edge: float,
    ratio: float,
) -> dict:
    enriched = bool(
        p_in >= int(config.min_positive_count)
        and np.isfinite(positive_fraction)
        and positive_fraction >= float(config.min_positive_fraction)
        and positive_fraction > out_fraction
    )
    return {
        "stem_node_id": node_id,
        "stem_n_in": len(desc),
        "stem_n_out": n_out,
        "stem_p_in": p_in,
        "stem_p_out": p_out,
        "stem_positive_fraction": positive_fraction,
        "stem_out_positive_fraction": out_fraction,
        "stem_enriched": enriched,
        "stem_gene_edge": gene_edge_float,
        "stem_species_edge": species_edge,
        "stem_ratio": ratio,
        "stem_species": ";".join(desc),
    }


def _stem_scan_summary(
    *,
    og_id: str,
    gene_tree: dendropy.Tree,
    species_tree: dendropy.Tree | None,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    orthology_pass: bool,
    length_sd_pass: bool,
    relaxed_max_copy: int,
    rer_epsilon: float,
    config: _StemScanConfig,
    diagnostics: list[str],
) -> tuple[dict, list[dict]]:
    summary = _empty_stem_summary()
    summary["stem_null_perms"] = int(config.null_perms)
    if not orthology_pass:
        diagnostics.append("stem_rer_skipped_orthology_filter_failed")
        return summary, []
    if not length_sd_pass:
        diagnostics.append("stem_rer_skipped_alignment_filter_failed")
        return summary, []
    if species_tree is None:
        diagnostics.append("stem_rer_skipped_missing_species_tree")
        return summary, []

    rows, ratios, masks = _stem_candidate_rows(
        gene_tree=gene_tree,
        species_tree=species_tree,
        species_list=species_list,
        phenotype=phenotype,
        sequence_lengths=sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        config=config,
    )
    summary["stem_n_candidates"] = len(rows)
    if not rows:
        diagnostics.append("stem_rer_skipped_no_candidate_clades")
        return summary, []

    enriched_idx = [i for i, row in enumerate(rows) if bool(row["stem_enriched"])]
    summary["stem_n_enriched"] = len(enriched_idx)
    if not enriched_idx:
        diagnostics.append("stem_rer_skipped_no_enriched_clades")
        return summary, rows

    best_idx = max(enriched_idx, key=lambda i: float(rows[i]["stem_ratio"]))
    best = rows[best_idx]
    _set_best_stem_summary(summary, best)
    if int(config.null_perms) <= 0:
        summary["stem_scan_p_method"] = "not_run"
        return summary, rows

    carrier_species_count = int(masks.shape[0])
    y = _stem_carrier_phenotype(
        gene_tree,
        species_list,
        phenotype,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if y is None or y.shape[0] != carrier_species_count:
        diagnostics.append("stem_rer_skipped_null_shape_mismatch")
        return summary, rows

    rng = np.random.default_rng(_stable_seed(og_id, int(config.seed)))
    null_stats = _stem_label_shuffle_null_stats(
        y=y,
        masks=masks,
        ratios=ratios,
        config=config,
        rng=rng,
    )
    summary["stem_scan_p"] = max_stat_empirical_p(
        float(summary["stem_best_ratio"]), null_stats
    )
    summary["stem_scan_p_method"] = "label_shuffle"
    return summary, rows


def _set_best_stem_summary(summary: dict, best: dict) -> None:
    summary.update(
        {
            "stem_best_ratio": float(best["stem_ratio"]),
            "stem_best_gene_edge": float(best["stem_gene_edge"]),
            "stem_best_species_edge": float(best["stem_species_edge"]),
            "stem_best_n_in": int(best["stem_n_in"]),
            "stem_best_p_in": int(best["stem_p_in"]),
            "stem_best_positive_fraction": float(best["stem_positive_fraction"]),
            "stem_best_species": str(best["stem_species"]),
        }
    )


def _stem_carrier_phenotype(
    gene_tree: dendropy.Tree,
    species_list: Sequence[str],
    phenotype: np.ndarray,
    sequence_lengths: dict[str, int] | None,
    *,
    relaxed_max_copy: int,
) -> np.ndarray | None:
    leaf_map = _representative_gene_leaf_map(
        gene_tree,
        species_list,
        sequence_lengths,
        relaxed_max_copy=relaxed_max_copy,
    )
    if leaf_map is None:
        return None
    carrier_species = [sp for sp in species_list if sp in leaf_map]
    return np.asarray(
        [float(phenotype[species_list.index(sp)]) for sp in carrier_species],
        dtype=float,
    )


def _stem_label_shuffle_null_stats(
    *,
    y: np.ndarray,
    masks: np.ndarray,
    ratios: np.ndarray,
    config: _StemScanConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    null_stats = np.zeros(int(config.null_perms), dtype=float)
    masks_float = masks.astype(float)
    n_in_vec = masks_float.sum(axis=0)
    n_out_vec = float(masks.shape[0]) - n_in_vec
    for idx in range(int(config.null_perms)):
        null_stats[idx] = _stem_label_shuffle_stat(
            y_perm=rng.permutation(y),
            masks_float=masks_float,
            ratios=ratios,
            n_in_vec=n_in_vec,
            n_out_vec=n_out_vec,
            config=config,
        )
    return null_stats


def _stem_label_shuffle_stat(
    *,
    y_perm: np.ndarray,
    masks_float: np.ndarray,
    ratios: np.ndarray,
    n_in_vec: np.ndarray,
    n_out_vec: np.ndarray,
    config: _StemScanConfig,
) -> float:
    p_in_vec = y_perm @ masks_float
    p_out_vec = float(np.sum(y_perm == 1.0)) - p_in_vec
    frac_vec = np.divide(
        p_in_vec,
        n_in_vec,
        out=np.full_like(p_in_vec, np.nan),
        where=n_in_vec > 0.0,
    )
    out_frac_vec = np.divide(
        p_out_vec,
        n_out_vec,
        out=np.full_like(p_out_vec, np.nan),
        where=n_out_vec > 0.0,
    )
    qualified = (
        (p_in_vec >= int(config.min_positive_count))
        & np.isfinite(frac_vec)
        & (frac_vec >= float(config.min_positive_fraction))
        & (frac_vec > out_frac_vec)
        & np.isfinite(ratios)
    )
    return float(np.max(ratios[qualified])) if bool(np.any(qualified)) else 0.0


def _initial_recommendation(
    orthology_pass: bool, length_sd_pass: bool, rer_p: float
) -> str:
    if not orthology_pass:
        return RECOMMEND_ORTHOLOGY_FAIL
    if not length_sd_pass:
        return RECOMMEND_ALIGNMENT_RISK
    if not np.isfinite(rer_p):
        return RECOMMEND_INSUFFICIENT_RER
    return RECOMMEND_NO_SIGNAL


def triage_gene_tree(
    tree_path: str | Path,
    prep: dict,
    *,
    species_tree: dendropy.Tree | str | Path | None = None,
    orthogroup_sequences_dir: str | Path | None = None,
    min_prevalence: float = 0.80,
    length_sd_frac: float = 0.15,
    rer_epsilon: float = 1e-6,
    relaxed_max_copy: int = 2,
    relaxed_max_multicopy_species: int = 2,
    relaxed_max_multicopy_fraction: float = 0.0,
    stem_min_clade_size: int = 2,
    stem_min_out_size: int = 10,
    stem_min_positive_count: int = 2,
    stem_min_positive_fraction: float = 0.80,
    stem_null_perms: int = 0,
    stem_seed: int = 0,
    stem_clade_rows: list[dict] | None = None,
    raw_count_vec: np.ndarray | None = None,
    species_terminal_lengths: dict[str, float] | None = None,
    species_path_lengths: dict[str, float] | None = None,
    rate_alpha: float | None = None,
    lambda_delta: float | None = None,
) -> dict:
    """Assess one orthogroup for external sequence-model follow-up suitability.

    ``rate_alpha`` and ``lambda_delta`` are accepted for compatibility with the
    earlier broad triage interface; the strict target funnel does not use them.
    """

    del rate_alpha, lambda_delta
    tree_path = Path(tree_path)
    og_id = tree_path.name.replace("_tree.txt", "").replace(".tree", "")
    gene_tree = load_sequence_gene_tree(tree_path)
    species_list = list(prep["species_list"])
    phenotype = np.asarray(prep["phenotype"], dtype=float).reshape(-1)
    diagnostics: list[str] = []

    counts = gene_copy_counts(gene_tree, species_list)
    count_vec = np.array([counts.get(sp, 0) for sp in species_list], dtype=float)
    state = _orthology_pass_state(
        count_vec,
        min_prevalence=min_prevalence,
        relaxed_max_copy=relaxed_max_copy,
        relaxed_max_multicopy_species=relaxed_max_multicopy_species,
        relaxed_max_multicopy_fraction=relaxed_max_multicopy_fraction,
    )
    orthology_fields = _orthology_row_fields(
        og_id=og_id,
        state=state,
        species_list=species_list,
        count_vec=count_vec,
        raw_count_vec=raw_count_vec,
    )
    orthology_pass = bool(orthology_fields["orthology_filter_pass"])
    if not orthology_pass:
        diagnostics.append("orthology_filter_failed")
    elif bool(state["relaxed_orthology_flag"]):
        diagnostics.append(
            "relaxed_orthology_used:"
            f"n_multicopy_species={int(state['n_multicopy_species'])},"
            f"max_copy={int(state['max_copy'])},"
            f"allowed_multicopy_species={int(state['allowed_multicopy_species'])}"
        )

    fasta_path = orthogroup_sequence_path(orthogroup_sequences_dir, og_id)
    sequence_lengths = fasta_lengths(fasta_path) if fasta_path is not None else None
    alignment_result = _alignment_metrics(
        gene_tree=gene_tree,
        species_list=species_list,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_frac=length_sd_frac,
        relaxed_max_copy=relaxed_max_copy,
        diagnostics=diagnostics,
    )
    length_sd_pass = bool(alignment_result[0])

    species_tree_obj, species_terminal, species_path = _species_tree_context(
        species_tree=species_tree,
        species_list=species_list,
        species_terminal_lengths=species_terminal_lengths,
        species_path_lengths=species_path_lengths,
    )

    rer_result = _rer_test(
        gene_tree=gene_tree,
        species_list=species_list,
        phenotype=phenotype,
        species_terminal_lengths=species_terminal,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        diagnostics=diagnostics,
    )
    rer_p = float(rer_result[1])
    path_result = _path_rer_test(
        gene_tree=gene_tree,
        species_list=species_list,
        phenotype=phenotype,
        species_path_lengths=species_path,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        diagnostics=diagnostics,
    )
    stem_config = _StemScanConfig(
        min_clade_size=int(stem_min_clade_size),
        min_out_size=int(stem_min_out_size),
        min_positive_count=int(stem_min_positive_count),
        min_positive_fraction=float(stem_min_positive_fraction),
        null_perms=int(stem_null_perms),
        seed=int(stem_seed),
    )
    stem_summary, stem_rows = _stem_scan_summary(
        og_id=og_id,
        gene_tree=gene_tree,
        species_tree=species_tree_obj,
        species_list=species_list,
        phenotype=phenotype,
        sequence_lengths=sequence_lengths,
        orthology_pass=orthology_pass,
        length_sd_pass=length_sd_pass,
        relaxed_max_copy=relaxed_max_copy,
        rer_epsilon=rer_epsilon,
        config=stem_config,
        diagnostics=diagnostics,
    )
    if stem_clade_rows is not None:
        for row in stem_rows:
            out_row = {"orthogroup_id": og_id}
            out_row.update(row)
            stem_clade_rows.append(out_row)
    recommendation = _initial_recommendation(orthology_pass, length_sd_pass, rer_p)

    out = {
        **orthology_fields,
        **_alignment_row_fields(
            fasta_path=fasta_path,
            result=alignment_result,
        ),
        **_terminal_rer_row_fields(
            result=rer_result,
        ),
        **_path_rer_row_fields(
            result=path_result,
        ),
        "sequence_signal_assays": "",
        "best_sequence_signal_fdr": float("nan"),
        "accelerated_rate_flag": False,
        "terminal_branch_mwu_p": rer_p,
        "topology_convergence_flag": False,
        "lambda_species": float("nan"),
        "lambda_gene": float("nan"),
        "sequence_triage_flag": False,
        "recommendation": recommendation,
        "diagnostics": ";".join(diagnostics),
    }
    out.update(stem_summary)
    return out


def _orthology_row_fields(
    *,
    og_id: str,
    state: dict[str, float | bool | int],
    species_list: Sequence[str],
    count_vec: np.ndarray,
    raw_count_vec: np.ndarray | None,
) -> dict:
    n_species = int(state["n_species_total"])
    raw_mean_copy, raw_var_copy, raw_constant_nonzero = _raw_copy_metadata(
        raw_count_vec, n_species
    )
    return {
        "orthogroup_id": og_id,
        "orthology_filter_pass": bool(state["orthology_filter_pass"]),
        "strict_orthology_filter_pass": bool(state["strict_orthology_filter_pass"]),
        "relaxed_orthology_filter_pass": bool(state["relaxed_orthology_filter_pass"]),
        "relaxed_orthology_flag": bool(state["relaxed_orthology_flag"]),
        "n_multicopy_species": int(state["n_multicopy_species"]),
        "allowed_multicopy_species": int(state["allowed_multicopy_species"]),
        "multicopy_species": _multicopy_species_label(species_list, count_vec),
        "one_to_one_gene_copy_flag": bool(np.all(count_vec == 1.0)),
        "constant_nonzero_copy_flag": bool(
            np.all(count_vec > 0.0) and np.nanvar(count_vec) == 0.0
        ),
        "max_gene_copy": int(state["max_copy"]),
        "prevalence": float(state["prevalence"]),
        "mean_gene_copy": (
            float(np.nanmean(count_vec)) if count_vec.size else float("nan")
        ),
        "var_gene_copy": (
            float(np.nanvar(count_vec)) if count_vec.size else float("nan")
        ),
        "raw_mean_copy": raw_mean_copy,
        "raw_var_copy": raw_var_copy,
        "raw_constant_nonzero_copy_flag": raw_constant_nonzero,
        "n_species_total": n_species,
        "n_species_with_gene": int(state["n_species_with_gene"]),
    }


def _alignment_row_fields(
    *,
    fasta_path: Path | None,
    result: tuple[bool, float, float, float, int],
) -> dict:
    length_sd_pass, median_length, length_sd, length_sd_fraction, n_lengths = result
    return {
        "sequence_fasta": str(fasta_path) if fasta_path is not None else "",
        "length_sd_pass": length_sd_pass,
        "median_aa_length": median_length,
        "length_sd": length_sd,
        "length_sd_fraction": length_sd_fraction,
        "n_lengths": n_lengths,
    }


def _terminal_rer_row_fields(
    *,
    result: tuple[float, float, int, int, float, float],
) -> dict:
    rer_u, rer_p, rer_n_pos, rer_n_neg, median_rer_pos, median_rer_neg = result
    return {
        "rer_mannwhitney_u": rer_u,
        "rer_mannwhitney_p": rer_p,
        "rer_fdr": float("nan"),
        "rer_n_positive": rer_n_pos,
        "rer_n_negative": rer_n_neg,
        "median_rer_positive": median_rer_pos,
        "median_rer_negative": median_rer_neg,
    }


def _path_rer_row_fields(
    *,
    result: tuple[float, float, int, int, float, float],
) -> dict:
    path_u, path_p, path_n_pos, path_n_neg, median_path_pos, median_path_neg = result
    return {
        "path_rer_mannwhitney_u": path_u,
        "path_rer_mannwhitney_p": path_p,
        "path_rer_fdr": float("nan"),
        "path_rer_n_positive": path_n_pos,
        "path_rer_n_negative": path_n_neg,
        "median_path_rer_positive": median_path_pos,
        "median_path_rer_negative": median_path_neg,
    }


def _apply_fdr_and_recommendations(
    rows: list[dict],
    *,
    prime_fdr_alpha: float,
    weak_fdr_alpha: float,
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    _ensure_sequence_signal_columns(df)

    gate_valid = df["orthology_filter_pass"].astype(bool) & df["length_sd_pass"].astype(
        bool
    )
    for _assay, p_col, fdr_col in SEQUENCE_SIGNAL_ASSAYS:
        _assign_assay_fdr(df, gate_valid, p_col, fdr_col)

    for idx, row in zip(df.index, df.to_dict("records")):
        recommendation = _sequence_recommendation_for_row(
            row,
            prime_fdr_alpha=prime_fdr_alpha,
            weak_fdr_alpha=weak_fdr_alpha,
        )
        if _sequence_signal_gates_pass(row):
            best_fdr, assays = _row_signal_summary(row, weak_fdr_alpha)
            df.at[idx, "best_sequence_signal_fdr"] = best_fdr
            df.at[idx, "sequence_signal_assays"] = ";".join(assays)
        _set_sequence_recommendation_flags(df, idx, recommendation)
    return df


def _ensure_sequence_signal_columns(df: pd.DataFrame) -> None:
    for _assay, _p_col, fdr_col in SEQUENCE_SIGNAL_ASSAYS:
        if fdr_col not in df:
            df[fdr_col] = np.nan
    if "sequence_signal_assays" not in df:
        df["sequence_signal_assays"] = ""
    if "best_sequence_signal_fdr" not in df:
        df["best_sequence_signal_fdr"] = np.nan


def _assign_assay_fdr(
    df: pd.DataFrame, gate_valid: pd.Series, p_col: str, fdr_col: str
) -> None:
    if p_col not in df:
        return
    p_numeric = pd.to_numeric(df[p_col], errors="coerce")
    valid = gate_valid & np.isfinite(p_numeric)
    if not bool(valid.any()):
        return
    p = pd.to_numeric(df.loc[valid, p_col], errors="coerce").to_numpy(dtype=float)
    df.loc[valid, fdr_col] = bh_fdr(p)


def _sequence_signal_gates_pass(row: pd.Series | dict) -> bool:
    return bool(row.get("orthology_filter_pass", False)) and bool(
        row.get("length_sd_pass", False)
    )


def _row_signal_fdrs(row: pd.Series | dict) -> list[tuple[str, float]]:
    return [
        (assay, fdr)
        for assay, _p_col, fdr_col in SEQUENCE_SIGNAL_ASSAYS
        if np.isfinite(fdr := _row_float(row, fdr_col))
    ]


def _row_float(row: pd.Series | dict, key: str) -> float:
    try:
        return float(row.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def _row_signal_summary(
    row: pd.Series | dict, weak_fdr_alpha: float
) -> tuple[float, list[str]]:
    signal_fdrs = _row_signal_fdrs(row)
    if not signal_fdrs:
        return float("nan"), []
    best_fdr = min(fdr for _assay, fdr in signal_fdrs)
    assays = [assay for assay, fdr in signal_fdrs if fdr <= float(weak_fdr_alpha)]
    return best_fdr, assays


def _sequence_recommendation_for_row(
    row: pd.Series | dict,
    *,
    prime_fdr_alpha: float,
    weak_fdr_alpha: float,
) -> str:
    if not bool(row.get("orthology_filter_pass", False)):
        return RECOMMEND_ORTHOLOGY_FAIL
    if not bool(row.get("length_sd_pass", False)):
        return RECOMMEND_ALIGNMENT_RISK
    best_fdr, _assays = _row_signal_summary(row, weak_fdr_alpha)
    if not np.isfinite(best_fdr):
        return RECOMMEND_INSUFFICIENT_RER
    if best_fdr <= float(prime_fdr_alpha):
        return RECOMMEND_PRIME
    if best_fdr <= float(weak_fdr_alpha):
        return RECOMMEND_WEAK
    return RECOMMEND_NO_SIGNAL


def _set_sequence_recommendation_flags(
    df: pd.DataFrame, idx: object, recommendation: str
) -> None:
    is_target = recommendation in {RECOMMEND_PRIME, RECOMMEND_WEAK}
    df.at[idx, "recommendation"] = recommendation
    df.at[idx, "sequence_triage_flag"] = is_target
    df.at[idx, "accelerated_rate_flag"] = is_target


def run_sequence_triage(
    *,
    prep_npz: str | Path,
    out_csv: str | Path,
    gene_tree_glob: str | None = None,
    gene_tree_list: str | None = None,
    species_tree: str | Path | None = None,
    orthogroup_sequences_dir: str | Path | None = None,
    targets_csv: str | Path | None = None,
    stem_clades_csv: str | Path | None = None,
    count_matrix: str | Path | None = None,
    count_matrix_cache: str | Path | None = None,
    count_matrix_sep: str | None = None,
    matrix_read_batch_size: int = 20000,
    min_prevalence: float = 0.80,
    length_sd_frac: float = 0.15,
    rer_epsilon: float = 1e-6,
    relaxed_max_copy: int = 2,
    relaxed_max_multicopy_species: int = 2,
    relaxed_max_multicopy_fraction: float = 0.0,
    disable_count_copy_prefilter: bool = True,
    stem_min_clade_size: int = 2,
    stem_min_out_size: int = 10,
    stem_min_positive_count: int = 2,
    stem_min_positive_fraction: float = 0.80,
    stem_null_perms: int = 0,
    stem_seed: int = 0,
    prime_fdr_alpha: float = 0.05,
    weak_fdr_alpha: float = 0.10,
    rate_alpha: float | None = None,
    lambda_delta: float | None = None,
) -> dict[str, Path]:
    del rate_alpha, lambda_delta
    prep = load_prep_npz(prep_npz)
    species_tree_obj = (
        load_species_tree(species_tree) if species_tree is not None else None
    )
    species_list = list(prep["species_list"])
    species_terminal_lengths, species_path_lengths = _species_length_context(
        species_tree_obj, species_list
    )
    tree_paths = iter_gene_tree_paths(
        glob_expr=gene_tree_glob, list_file=gene_tree_list
    )
    count_store, raw_counts_by_og = _count_context(
        count_matrix=count_matrix,
        count_matrix_cache=count_matrix_cache,
        count_matrix_sep=count_matrix_sep,
        matrix_read_batch_size=matrix_read_batch_size,
        species_list=species_list,
        tree_paths=tree_paths,
    )
    rows, stem_clade_rows = _collect_sequence_triage_rows(
        _SequenceTriageRunContext(
            prep=prep,
            species_tree_obj=species_tree_obj,
            species_list=species_list,
            species_terminal_lengths=species_terminal_lengths,
            species_path_lengths=species_path_lengths,
            tree_paths=tree_paths,
            count_store=count_store,
            raw_counts_by_og=raw_counts_by_og,
            orthogroup_sequences_dir=orthogroup_sequences_dir,
            min_prevalence=min_prevalence,
            length_sd_frac=length_sd_frac,
            rer_epsilon=rer_epsilon,
            relaxed_max_copy=relaxed_max_copy,
            relaxed_max_multicopy_species=relaxed_max_multicopy_species,
            relaxed_max_multicopy_fraction=relaxed_max_multicopy_fraction,
            disable_count_copy_prefilter=disable_count_copy_prefilter,
            stem_min_clade_size=stem_min_clade_size,
            stem_min_out_size=stem_min_out_size,
            stem_min_positive_count=stem_min_positive_count,
            stem_min_positive_fraction=stem_min_positive_fraction,
            stem_null_perms=stem_null_perms,
            stem_seed=stem_seed,
            collect_stem_clades=stem_clades_csv is not None,
        )
    )

    audit_df = _apply_fdr_and_recommendations(
        rows,
        prime_fdr_alpha=prime_fdr_alpha,
        weak_fdr_alpha=weak_fdr_alpha,
    )
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(out, index=False)

    outputs = {"audit": out}
    if targets_csv is not None:
        outputs["targets"] = _write_targets_csv(audit_df, targets_csv)
    if stem_clades_csv is not None:
        outputs["stem_clades"] = _write_stem_clades_csv(
            stem_clade_rows, stem_clades_csv
        )
    return outputs


def _collect_sequence_triage_rows(
    context: _SequenceTriageRunContext,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    stem_clade_rows: list[dict] = []
    for path in context.tree_paths:
        row = _sequence_triage_row_for_path(path, context, stem_clade_rows)
        rows.append(row)
    return rows, stem_clade_rows


def _sequence_triage_row_for_path(
    path: Path, context: _SequenceTriageRunContext, stem_clade_rows: list[dict]
) -> dict:
    og_id = _orthogroup_id_from_tree_path(path)
    raw_count_vec = _raw_count_vector(
        context.count_store, context.raw_counts_by_og, og_id
    )
    prefilter_row = _sequence_triage_prefilter_row(og_id, raw_count_vec, context)
    if prefilter_row is not None:
        return prefilter_row
    return triage_gene_tree(
        path,
        context.prep,
        species_tree=context.species_tree_obj,
        orthogroup_sequences_dir=context.orthogroup_sequences_dir,
        min_prevalence=context.min_prevalence,
        length_sd_frac=context.length_sd_frac,
        rer_epsilon=context.rer_epsilon,
        relaxed_max_copy=context.relaxed_max_copy,
        relaxed_max_multicopy_species=context.relaxed_max_multicopy_species,
        relaxed_max_multicopy_fraction=context.relaxed_max_multicopy_fraction,
        stem_min_clade_size=context.stem_min_clade_size,
        stem_min_out_size=context.stem_min_out_size,
        stem_min_positive_count=context.stem_min_positive_count,
        stem_min_positive_fraction=context.stem_min_positive_fraction,
        stem_null_perms=context.stem_null_perms,
        stem_seed=context.stem_seed,
        stem_clade_rows=stem_clade_rows if context.collect_stem_clades else None,
        raw_count_vec=raw_count_vec,
        species_terminal_lengths=context.species_terminal_lengths,
        species_path_lengths=context.species_path_lengths,
    )


def _sequence_triage_prefilter_row(
    og_id: str, raw_count_vec: np.ndarray | None, context: _SequenceTriageRunContext
) -> dict | None:
    if raw_count_vec is None or context.disable_count_copy_prefilter:
        return None
    return _count_matrix_orthology_failure_row(
        _CountMatrixOrthologyFailureRequest(
            og_id=og_id,
            raw_count_vec=raw_count_vec,
            species_list=context.species_list,
            min_prevalence=context.min_prevalence,
            relaxed_max_copy=context.relaxed_max_copy,
            relaxed_max_multicopy_species=context.relaxed_max_multicopy_species,
            relaxed_max_multicopy_fraction=context.relaxed_max_multicopy_fraction,
        )
    )


def _species_length_context(
    species_tree_obj: dendropy.Tree | None, species_list: Sequence[str]
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    if species_tree_obj is None:
        return None, None
    return (
        species_terminal_branch_lengths(species_tree_obj, species_list),
        species_root_to_tip_lengths(species_tree_obj, species_list),
    )


def _species_tree_context(
    *,
    species_tree: dendropy.Tree | str | Path | None,
    species_list: Sequence[str],
    species_terminal_lengths: dict[str, float] | None,
    species_path_lengths: dict[str, float] | None,
) -> tuple[dendropy.Tree | None, dict[str, float] | None, dict[str, float] | None]:
    species_tree_obj = (
        load_species_tree(species_tree) if isinstance(species_tree, (str, Path)) else species_tree
    )
    species_terminal = species_terminal_lengths
    species_path = species_path_lengths
    if species_tree_obj is None:
        return species_tree_obj, species_terminal, species_path
    if species_terminal is None:
        species_terminal = species_terminal_branch_lengths(
            species_tree_obj, species_list
        )
    if species_path is None:
        species_path = species_root_to_tip_lengths(species_tree_obj, species_list)
    return species_tree_obj, species_terminal, species_path


def _count_context(
    *,
    count_matrix: str | Path | None,
    count_matrix_cache: str | Path | None,
    count_matrix_sep: str | None,
    matrix_read_batch_size: int,
    species_list: Sequence[str],
    tree_paths: Sequence[Path],
) -> tuple[MatrixStore | None, dict[str, np.ndarray] | None]:
    if count_matrix is None and count_matrix_cache is None:
        return None, None
    count_store = MatrixStore(
        matrix_path=count_matrix,
        cache_path=count_matrix_cache,
        species_list=species_list,
        sep=count_matrix_sep,
        chunksize=matrix_read_batch_size,
        default_feature_type="orthogroup",
    )
    if count_matrix_cache is not None:
        return count_store, None
    og_ids = [_orthogroup_id_from_tree_path(path) for path in tree_paths]
    raw_counts_by_og = {
        row_id: row.counts for row_id, row in count_store.get_rows(og_ids).items()
    }
    return count_store, raw_counts_by_og


def _orthogroup_id_from_tree_path(path: str | Path) -> str:
    return Path(path).name.replace("_tree.txt", "").replace(".tree", "")


def _raw_count_vector(
    count_store: MatrixStore | None,
    raw_counts_by_og: dict[str, np.ndarray] | None,
    og_id: str,
) -> np.ndarray | None:
    if raw_counts_by_og is not None:
        return raw_counts_by_og.get(og_id)
    if count_store is None:
        return None
    count_row = count_store.get_row(og_id)
    return None if count_row is None else count_row.counts


def _write_targets_csv(audit_df: pd.DataFrame, targets_csv: str | Path) -> Path:
    if "orthology_filter_pass" in audit_df.columns:
        targets = audit_df[audit_df["orthology_filter_pass"].astype(bool)].copy()
    else:
        targets = audit_df.copy()
    targets = _sort_sequence_targets(targets)
    target_out = Path(targets_csv)
    target_out.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(target_out, index=False)
    return target_out


def _sort_sequence_targets(targets: pd.DataFrame) -> pd.DataFrame:
    if targets.empty:
        return targets
    sort_col = (
        "best_sequence_signal_fdr"
        if "best_sequence_signal_fdr" in targets.columns
        else "rer_fdr"
    )
    return targets.sort_values(
        [sort_col, "orthogroup_id"], na_position="last"
    ).reset_index(drop=True)


def _write_stem_clades_csv(
    stem_clade_rows: Sequence[dict], stem_clades_csv: str | Path
) -> Path:
    stem_out = Path(stem_clades_csv)
    stem_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stem_clade_rows).to_csv(stem_out, index=False)
    return stem_out
