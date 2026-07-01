"""Species-label normalization and gene-tree leaf matching helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence


def leaf_label(leaf) -> str:
    if getattr(leaf, "taxon", None) is not None and leaf.taxon.label is not None:
        return leaf.taxon.label
    return getattr(leaf, "label", None) or ""


def normalize_species_label(label: str) -> str:
    """Normalize common OrthoFinder/gene-tree leaf labels to species names."""

    base = (label or "").strip()
    if "|" in base:
        base = base.split("|", 1)[0].strip()
        parts = [p for p in base.split("_") if p]
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return base
    return re.sub(r"_g\d+(?:\.t\d+)?$", "", base)


def match_species_from_label(label: str, species_list: Sequence[str]) -> str | None:
    """Return the known species matched by a gene-tree leaf label.

    OrthoFinder outputs appear in several conventions:
    ``Species|gene``, ``Species_g1.t1``, and for some prokaryote runs
    ``Species_contig_gene`` with FASTA headers containing only ``contig_gene``.
    The latter cannot be handled by generic regex stripping, so matching uses the
    longest known species prefix.
    """

    if not species_list:
        return None
    species_set = set(species_list)
    raw = (label or "").strip()
    normalized = normalize_species_label(raw)
    if normalized in species_set:
        return normalized

    raw_prefix = raw.split("|", 1)[0].strip()
    raw_prefix = normalize_species_label(raw_prefix)
    if raw_prefix in species_set:
        return raw_prefix

    matches = [
        sp for sp in species_list if raw_prefix == sp or raw_prefix.startswith(f"{sp}_")
    ]
    if not matches:
        return None
    return max(matches, key=len)


def strip_species_prefix_from_label(
    label: str, species_list: Sequence[str]
) -> str | None:
    """Return the gene/contig suffix after a known species prefix, if present."""

    raw = (label or "").strip()
    species = match_species_from_label(raw, species_list)
    if species is None:
        return None
    if raw == species:
        return ""
    if raw.startswith(f"{species}_"):
        return raw[len(species) + 1 :]
    if raw.startswith(f"{species}|"):
        return raw[len(species) + 1 :]
    return None
