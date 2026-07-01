"""Parsers for OrthoFinder HOG, duplication, and putative-xenolog outputs."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, fields, replace
import re
from pathlib import Path

import pandas as pd

from orthoglmm.feature_matrix import FeatureMatrixBundle, bundle_from_count_dataframe


_SPLIT_RE = re.compile(r"[,;\s]+")


@dataclass(frozen=True)
class _HogCandidate:
    parent: str
    mask: set[str]
    count_row: dict
    meta_row: dict


@dataclass(frozen=True)
class _HogSelectionOptions:
    prune_similarity: float
    max_per_parent: int


@dataclass(frozen=True)
class _HogTableContext:
    level: str
    path: Path
    species_list: list[str]
    species_cols: set[str]
    og_col: str | None


@dataclass(frozen=True)
class _HogPruneContext:
    counts: pd.DataFrame
    meta: pd.DataFrame
    species_list: list[str]
    similarity: float


@dataclass(frozen=True)
class _DuplicationColumns:
    og_col: str
    node_col: str | None
    support_col: str | None
    type_col: str | None
    gene_cols: list[str]


@dataclass(frozen=True)
class _DuplicationContext:
    columns: _DuplicationColumns
    gene_to_species: dict[str, str]
    species_list: list[str]
    path: Path


@dataclass(frozen=True)
class _DuplicationEvent:
    event_id: str
    og_id: str
    row: dict


@dataclass(frozen=True)
class OrthofinderFeatureOptions:
    include_orthogroups: bool = True
    include_hogs: bool = True
    include_duplications: bool = True
    include_xenologs: bool = True
    hog_prune_similarity: float = 0.95
    hog_max_per_parent: int = 0
    hog_levels: str | list[str] | None = "auto"


@dataclass(frozen=True)
class OrthofinderFeatureRequest:
    results_dir: str | Path
    species_list: list[str]
    options: OrthofinderFeatureOptions | None = None


@dataclass(frozen=True)
class HogParseOptions:
    prune_similarity: float = 0.95
    max_per_parent: int = 0
    levels: str | list[str] | None = None


@dataclass(frozen=True)
class HogParseRequest:
    results_dir: str | Path
    species_list: list[str]
    options: HogParseOptions | None = None


def _split_genes(value) -> list[str]:
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [token for token in _SPLIT_RE.split(text) if token and token != "-"]


def _standard_id(value: str) -> str:
    return str(value).strip()


def _find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _empty_feature_bundle(species_list: list[str]) -> FeatureMatrixBundle:
    return bundle_from_count_dataframe(
        pd.DataFrame(columns=["feature_id", *species_list]),
        species_list,
        metadata=pd.DataFrame(columns=["feature_id", "feature_type"]),
    )


def _jaccard_mask(a: set[str], b: set[str]) -> float:
    union = len(a | b)
    return 1.0 if union == 0 else len(a & b) / union


def orthogroups_table_path(results_dir: str | Path) -> Path | None:
    base = Path(results_dir)
    return _find_first_existing(
        [
            base / "Orthogroups" / "Orthogroups.tsv",
            base / "Orthogroups.tsv",
        ]
    )


def orthogroup_counts_path(results_dir: str | Path) -> Path | None:
    base = Path(results_dir)
    return _find_first_existing(
        [
            base / "Orthogroups" / "Orthogroups.GeneCount.tsv",
            base / "Orthogroups.GeneCount.tsv",
        ]
    )


def duplication_table_path(results_dir: str | Path) -> Path | None:
    base = Path(results_dir)
    return _find_first_existing(
        [
            base / "Gene_Duplication_Events" / "Duplications.tsv",
            base / "Duplications.tsv",
        ]
    )


def _natural_hog_key(path: Path) -> tuple[int, str]:
    match = re.search(r"N(\d+)$", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def hog_table_paths(
    results_dir: str | Path, levels: str | list[str] | None = None
) -> list[Path]:
    paths = _collect_hog_table_paths(Path(results_dir))
    return _select_hog_levels(paths, levels)


def _collect_hog_table_paths(base: Path) -> list[Path]:
    hog_root = base / "Phylogenetic_Hierarchical_Orthogroups"
    paths: list[Path] = []
    if hog_root.is_dir():
        paths.extend(sorted(hog_root.glob("N*.tsv")))
    n0_path = hog_root / "N0.tsv"
    if n0_path.exists():
        paths.append(n0_path)
    return sorted(set(paths), key=_natural_hog_key)


def _select_hog_levels(paths: list[Path], levels: str | list[str] | None) -> list[Path]:
    paths = sorted(set(paths), key=_natural_hog_key)
    if levels is None or levels == "all":
        return paths
    if levels == "auto":
        return paths[:1]
    wanted = _normalize_hog_levels(levels)
    return [path for path in paths if path.stem in wanted]


def _normalize_hog_levels(levels: str | list[str]) -> set[str]:
    raw_levels = levels.split(",") if isinstance(levels, str) else levels
    return {
        str(level).strip().removesuffix(".tsv")
        for level in raw_levels
        if str(level).strip()
    }


def xenolog_paths(results_dir: str | Path) -> list[Path]:
    base = Path(results_dir)
    xenolog_dir = base / "Putative_Xenologs"
    if xenolog_dir.is_dir():
        return sorted(
            p
            for p in xenolog_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".")
        )
    return []


def build_gene_maps(
    results_dir: str | Path, species_list: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Build gene-to-species and gene-to-orthogroup maps from Orthogroups.tsv."""

    path = orthogroups_table_path(results_dir)
    if path is None:
        return {}, {}
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if df.empty:
        return {}, {}
    og_col = df.columns[0]
    gene_to_species: dict[str, str] = {}
    gene_to_og: dict[str, str] = {}
    species_cols = [sp for sp in species_list if sp in df.columns]
    for row in df.to_dict("records"):
        og_id = _standard_id(row[og_col])
        for gene, species in _iter_gene_species_pairs(row, species_cols):
            gene_to_species[gene] = species
            gene_to_og[gene] = og_id
    return gene_to_species, gene_to_og


def _iter_gene_species_pairs(row: dict, species_cols: list[str]):
    for species in species_cols:
        for gene in _split_genes(row[species]):
            yield gene, species


def parse_orthogroups(
    results_dir: str | Path, species_list: list[str]
) -> FeatureMatrixBundle:
    """Parse OrthoFinder flat orthogroup gene counts."""

    path = orthogroup_counts_path(results_dir)
    if path is None:
        return _empty_feature_bundle(species_list)
    df = pd.read_csv(path, sep="\t")
    if df.empty:
        return _empty_feature_bundle(species_list)
    first_col = df.columns[0]
    counts = df.rename(columns={first_col: "feature_id"})
    metadata = pd.DataFrame(
        {
            "feature_id": counts["feature_id"].astype(str),
            "feature_type": "orthogroup",
            "parent_orthogroup_id": counts["feature_id"].astype(str),
            "source_file": str(path),
        }
    )
    return bundle_from_count_dataframe(counts, species_list, metadata=metadata)


def _hog_count_row(
    *,
    context: _HogTableContext,
    feature_id: str,
    row: dict[str, str],
) -> dict:
    count_row = {"feature_id": f"HOG:{context.level}:{feature_id}"}
    for species in context.species_list:
        count_row[species] = (
            len(_split_genes(row.get(species, "")))
            if species in context.species_cols
            else 0
        )
    return count_row


def _hog_parent(row: dict[str, str], context: _HogTableContext, feature_id: str) -> str:
    if context.og_col:
        return _standard_id(row.get(context.og_col, ""))
    return feature_id.split(".")[0]


def _hog_metadata_row(
    *, count_row: dict, parent: str, context: _HogTableContext
) -> dict[str, object]:
    return {
        "feature_id": count_row["feature_id"],
        "feature_type": "hog",
        "parent_orthogroup_id": parent,
        "source_level": context.level,
        "source_file": str(context.path),
    }


def _iter_hog_candidates(path: Path, species_list: list[str]) -> list[_HogCandidate]:
    candidates: list[_HogCandidate] = []
    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return candidates
        id_col = "HOG" if "HOG" in reader.fieldnames else reader.fieldnames[0]
        og_col = "OG" if "OG" in reader.fieldnames else None
        species_cols = {sp for sp in species_list if sp in reader.fieldnames}
        context = _HogTableContext(
            level=path.stem,
            path=path,
            species_list=species_list,
            species_cols=species_cols,
            og_col=og_col,
        )
        for row in reader:
            feature_id = _standard_id(row.get(id_col, ""))
            if not feature_id:
                continue
            count_row = _hog_count_row(
                context=context,
                feature_id=feature_id,
                row=row,
            )
            mask = {sp for sp in species_list if int(count_row[sp]) > 0}
            parent = _hog_parent(row, context, feature_id)
            meta_row = _hog_metadata_row(
                count_row=count_row, parent=parent, context=context
            )
            candidates.append(
                _HogCandidate(
                    parent=parent,
                    mask=mask,
                    count_row=count_row,
                    meta_row=meta_row,
                )
            )
    return candidates


def _add_selected_hog_candidate(
    selected: dict[str, list[_HogCandidate]],
    *,
    candidate: _HogCandidate,
    options: _HogSelectionOptions,
) -> None:
    group = selected[candidate.parent]
    for idx, existing in enumerate(group):
        if _jaccard_mask(candidate.mask, existing.mask) < options.prune_similarity:
            continue
        if len(candidate.mask) > len(existing.mask) or (
            len(candidate.mask) == len(existing.mask)
            and str(candidate.meta_row["feature_id"])
            < str(existing.meta_row["feature_id"])
        ):
            group[idx] = candidate
        return
    group.append(candidate)
    if options.max_per_parent and len(group) > options.max_per_parent:
        group.sort(key=lambda item: (-len(item.mask), str(item.meta_row["feature_id"])))
        del group[options.max_per_parent :]


def _hog_parse_options(overrides: dict) -> HogParseOptions:
    if not overrides:
        return HogParseOptions()
    valid_fields = {field.name for field in fields(HogParseOptions)}
    unknown = sorted(set(overrides) - valid_fields)
    if unknown:
        raise TypeError(f"unexpected HOG option(s): {', '.join(unknown)}")
    return HogParseOptions(**overrides)


def _hog_parse_request_from_args(
    request_or_results_dir: HogParseRequest | str | Path,
    species_list: list[str] | None,
    kwargs: dict,
) -> HogParseRequest:
    if isinstance(request_or_results_dir, HogParseRequest):
        if species_list is not None or kwargs:
            raise TypeError("HogParseRequest cannot be combined with other arguments")
        return request_or_results_dir
    if species_list is None:
        raise TypeError("missing required argument: species_list")
    return HogParseRequest(
        results_dir=request_or_results_dir,
        species_list=species_list,
        options=_hog_parse_options(kwargs),
    )


def _parse_hogs_request(request: HogParseRequest) -> FeatureMatrixBundle:
    """Parse OrthoFinder HOG tables into species count features."""

    species_list = request.species_list
    opts = request.options or HogParseOptions()
    selected: dict[str, list[_HogCandidate]] = defaultdict(list)
    options = _HogSelectionOptions(
        prune_similarity=float(opts.prune_similarity),
        max_per_parent=int(opts.max_per_parent or 0),
    )
    for path in hog_table_paths(request.results_dir, levels=opts.levels):
        for candidate in _iter_hog_candidates(path, species_list):
            _add_selected_hog_candidate(
                selected,
                candidate=candidate,
                options=options,
            )

    rows = [
        candidate.count_row for entries in selected.values() for candidate in entries
    ]
    meta_rows = [
        candidate.meta_row for entries in selected.values() for candidate in entries
    ]
    if not rows:
        return _empty_feature_bundle(species_list)
    counts = pd.DataFrame(rows)
    metadata = pd.DataFrame(meta_rows)
    if opts.prune_similarity < 1.0 and not opts.max_per_parent:
        counts, metadata = prune_redundant_hogs(
            counts, metadata, species_list, similarity=float(opts.prune_similarity)
        )
    return FeatureMatrixBundle(
        counts=counts, metadata=metadata, species_list=species_list
    )


def parse_hogs(
    request_or_results_dir: HogParseRequest | str | Path,
    species_list: list[str] | None = None,
    **kwargs,
) -> FeatureMatrixBundle:
    """Parse OrthoFinder HOG tables into species count features."""

    request = _hog_parse_request_from_args(request_or_results_dir, species_list, kwargs)
    return _parse_hogs_request(request)


def _prune_redundant_hog_frames(
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    species_list: list[str],
    similarity: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop near-identical nested HOG masks within a parent OG."""

    keep: list[str] = []
    meta = metadata.set_index("feature_id", drop=False)
    context = _HogPruneContext(
        counts=counts,
        meta=meta,
        species_list=species_list,
        similarity=float(similarity),
    )
    for parent, ids in metadata.groupby("parent_orthogroup_id")["feature_id"]:
        keep.extend(_nonredundant_hog_ids(set(ids), context))
    keep_set = set(keep)
    return (
        counts[counts["feature_id"].isin(keep_set)].reset_index(drop=True),
        metadata[metadata["feature_id"].isin(keep_set)].reset_index(drop=True),
    )


def prune_redundant_hogs(
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    species_list: list[str],
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop near-identical nested HOG masks within a parent OG."""

    opts = dict(kwargs)
    similarity = float(opts.pop("similarity", 0.95))
    if opts:
        raise TypeError(f"unexpected prune option(s): {', '.join(sorted(opts))}")
    return _prune_redundant_hog_frames(counts, metadata, species_list, similarity)


def _nonredundant_hog_ids(ids: set[str], context: _HogPruneContext) -> list[str]:
    selected_masks: list[set[str]] = []
    keep: list[str] = []
    candidates = sorted(
        _hog_prune_candidates(context.counts, context.meta, ids, context.species_list)
    )
    for _, _, fid, mask in candidates:
        if any(
            _jaccard_mask(mask, existing) >= context.similarity
            for existing in selected_masks
        ):
            continue
        keep.append(fid)
        selected_masks.append(mask)
    return keep


def _hog_prune_candidates(
    counts: pd.DataFrame,
    meta: pd.DataFrame,
    ids: set[str],
    species_list: list[str],
) -> list[tuple[int, str, str, set[str]]]:
    sub = counts[counts["feature_id"].isin(ids)]
    candidates = []
    for row in sub.to_dict("records"):
        fid = str(row["feature_id"])
        mask = {sp for sp in species_list if float(row.get(sp, 0) or 0) > 0}
        candidates.append(
            (-len(mask), str(meta.loc[fid].get("source_level", "")), fid, mask)
        )
    return candidates


def _duplication_columns(
    df: pd.DataFrame,
) -> _DuplicationColumns:
    lower = {str(c).lower().strip(): c for c in df.columns}
    og_col = lower.get("orthogroup") or lower.get("og") or df.columns[0]
    node_col = lower.get("species tree node") or lower.get("species_tree_node")
    support_col = lower.get("support")
    type_col = lower.get("type")
    gene_cols = [
        c
        for c in df.columns
        if str(c).lower().strip().startswith("genes")
        or str(c).lower().strip() in {"gene 1", "gene 2", "gene1", "gene2"}
    ]
    return _DuplicationColumns(
        og_col=og_col,
        node_col=node_col,
        support_col=support_col,
        type_col=type_col,
        gene_cols=gene_cols,
    )


def _duplication_excess_by_species(
    row: dict,
    *,
    context: _DuplicationContext,
) -> dict[str, int]:
    genes = []
    for col in context.columns.gene_cols:
        genes.extend(_split_genes(row[col]))
    by_species = Counter(
        context.gene_to_species[g] for g in genes if g in context.gene_to_species
    )
    return {sp: max(int(by_species.get(sp, 0)) - 1, 0) for sp in context.species_list}


def _duplication_metadata_row(
    *,
    event: _DuplicationEvent,
    context: _DuplicationContext,
) -> dict[str, object]:
    columns = context.columns
    return {
        "feature_id": event.event_id,
        "feature_type": "duplication_event",
        "parent_orthogroup_id": event.og_id,
        "event_id": event.event_id,
        "species_tree_node": (
            event.row[columns.node_col] if columns.node_col else ""
        ),
        "support": event.row[columns.support_col] if columns.support_col else "",
        "event_type": event.row[columns.type_col] if columns.type_col else "",
        "source_file": str(context.path),
    }


def _aggregate_duplication_rows(
    aggregate: dict[str, Counter], species_list: list[str], path: Path
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    meta_rows: list[dict] = []
    for og_id, counts in sorted(aggregate.items()):
        fid = f"DUP_OG:{og_id}"
        rows.append(_feature_count_row(fid, counts, species_list))
        meta_rows.append(
            {
                "feature_id": fid,
                "feature_type": "duplication_orthogroup",
                "parent_orthogroup_id": og_id,
                "event_id": "",
                "species_tree_node": "",
                "support": "",
                "event_type": "aggregate",
                "source_file": str(path),
            }
        )
    return rows, meta_rows


def parse_duplications(
    results_dir: str | Path, species_list: list[str]
) -> FeatureMatrixBundle:
    """Parse OrthoFinder duplication events into event and OG-burden features."""

    path = duplication_table_path(results_dir)
    if path is None:
        return _empty_feature_bundle(species_list)
    gene_to_species, _ = build_gene_maps(results_dir, species_list)
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if df.empty:
        return _empty_feature_bundle(species_list)

    context = _DuplicationContext(
        columns=_duplication_columns(df),
        gene_to_species=gene_to_species,
        species_list=species_list,
        path=path,
    )
    rows: list[dict] = []
    meta_rows: list[dict] = []
    aggregate: dict[str, Counter] = defaultdict(Counter)
    for idx, row in enumerate(df.to_dict("records"), start=1):
        og_id = _standard_id(row[context.columns.og_col])
        if not og_id:
            continue
        excess = _duplication_excess_by_species(
            row,
            context=context,
        )
        if not any(excess.values()):
            continue
        event_id = f"DUP:{og_id}:{idx}"
        event = _DuplicationEvent(event_id=event_id, og_id=og_id, row=row)
        out = {"feature_id": event_id, **excess}
        rows.append(out)
        for sp, val in excess.items():
            aggregate[og_id][sp] += int(val)
        meta_rows.append(
            _duplication_metadata_row(
                event=event,
                context=context,
            )
        )

    aggregate_rows, aggregate_meta = _aggregate_duplication_rows(
        aggregate, species_list, path
    )
    rows.extend(aggregate_rows)
    meta_rows.extend(aggregate_meta)

    return FeatureMatrixBundle(
        counts=pd.DataFrame(rows, columns=["feature_id", *species_list]),
        metadata=pd.DataFrame(meta_rows),
        species_list=species_list,
    )


def parse_xenologs(
    results_dir: str | Path, species_list: list[str]
) -> FeatureMatrixBundle:
    """Aggregate OrthoFinder putative xenolog relationships by parent OG/species."""

    gene_to_species, gene_to_og = build_gene_maps(results_dir, species_list)
    burdens, pair_count = _xenolog_burden_counts(
        results_dir, gene_to_species, gene_to_og
    )
    rows, meta_rows = _xenolog_rows(burdens, pair_count, species_list, results_dir)
    return FeatureMatrixBundle(
        counts=pd.DataFrame(rows, columns=["feature_id", *species_list]),
        metadata=pd.DataFrame(meta_rows),
        species_list=species_list,
    )


def _xenolog_burden_counts(
    results_dir: str | Path,
    gene_to_species: dict[str, str],
    gene_to_og: dict[str, str],
) -> tuple[dict[str, Counter], Counter]:
    burdens: dict[str, Counter] = defaultdict(Counter)
    pair_count: Counter = Counter()
    for gene in _iter_xenolog_genes(results_dir):
        if gene not in gene_to_species or gene not in gene_to_og:
            continue
        og_id = gene_to_og[gene]
        burdens[og_id][gene_to_species[gene]] += 1
        pair_count[og_id] += 1
    return burdens, pair_count


def _iter_xenolog_genes(results_dir: str | Path):
    for path in xenolog_paths(results_dir):
        text = path.read_text(errors="ignore")
        yield from set(_SPLIT_RE.split(text))


def _xenolog_rows(
    burdens: dict[str, Counter],
    pair_count: Counter,
    species_list: list[str],
    results_dir: str | Path,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    meta_rows: list[dict] = []
    for og_id, counts in sorted(burdens.items()):
        fid = f"XENOLOG_OG:{og_id}"
        rows.append(_feature_count_row(fid, counts, species_list))
        meta_rows.append(
            {
                "feature_id": fid,
                "feature_type": "xenolog_orthogroup",
                "parent_orthogroup_id": og_id,
                "xenolog_status": "putative",
                "xenolog_gene_mentions": int(pair_count[og_id]),
                "source_file": str(Path(results_dir) / "Putative_Xenologs"),
            }
        )
    return rows, meta_rows


def _feature_count_row(
    feature_id: str, counts: Counter, species_list: list[str]
) -> dict[str, object]:
    return {
        "feature_id": feature_id,
        **{sp: int(counts.get(sp, 0)) for sp in species_list},
    }


def _orthofinder_feature_options(
    options: OrthofinderFeatureOptions | None,
    overrides: dict,
) -> OrthofinderFeatureOptions:
    base = options or OrthofinderFeatureOptions()
    if not overrides:
        return base
    valid_fields = {field.name for field in fields(OrthofinderFeatureOptions)}
    unknown = sorted(set(overrides) - valid_fields)
    if unknown:
        raise TypeError(f"unexpected option(s): {', '.join(unknown)}")
    return replace(base, **overrides)


def _load_orthofinder_feature_request(
    request: OrthofinderFeatureRequest,
) -> FeatureMatrixBundle:
    """Load all requested OrthoFinder-derived feature classes."""

    results_dir = request.results_dir
    species_list = request.species_list
    opts = request.options or OrthofinderFeatureOptions()
    bundles: list[FeatureMatrixBundle] = []
    if opts.include_orthogroups:
        bundles.append(parse_orthogroups(results_dir, species_list))
    if opts.include_hogs:
        bundles.append(
            parse_hogs(
                results_dir,
                species_list,
                prune_similarity=opts.hog_prune_similarity,
                max_per_parent=int(opts.hog_max_per_parent or 0),
                levels=opts.hog_levels,
            )
        )
    if opts.include_duplications:
        bundles.append(parse_duplications(results_dir, species_list))
    if opts.include_xenologs:
        bundles.append(parse_xenologs(results_dir, species_list))

    count_parts = [b.counts for b in bundles if not b.counts.empty]
    meta_parts = [b.metadata for b in bundles if not b.metadata.empty]
    if not count_parts:
        return bundle_from_count_dataframe(
            pd.DataFrame(columns=["feature_id", *species_list]),
            species_list,
            metadata=pd.DataFrame(columns=["feature_id", "feature_type"]),
        )
    return FeatureMatrixBundle(
        counts=pd.concat(count_parts, ignore_index=True),
        metadata=pd.concat(meta_parts, ignore_index=True),
        species_list=species_list,
    )


def _orthofinder_feature_request_from_args(
    request_or_results_dir: OrthofinderFeatureRequest | str | Path,
    species_list: list[str] | None,
    kwargs: dict,
) -> OrthofinderFeatureRequest:
    if isinstance(request_or_results_dir, OrthofinderFeatureRequest):
        if species_list is not None or kwargs:
            raise TypeError(
                "OrthofinderFeatureRequest cannot be combined with other arguments"
            )
        return request_or_results_dir
    if species_list is None:
        raise TypeError("missing required argument: species_list")
    options = kwargs.pop("options", None)
    return OrthofinderFeatureRequest(
        results_dir=request_or_results_dir,
        species_list=species_list,
        options=_orthofinder_feature_options(options, kwargs),
    )


def load_orthofinder_features(
    request_or_results_dir: OrthofinderFeatureRequest | str | Path,
    species_list: list[str] | None = None,
    **kwargs,
) -> FeatureMatrixBundle:
    """Load all requested OrthoFinder-derived feature classes."""

    request = _orthofinder_feature_request_from_args(
        request_or_results_dir, species_list, kwargs
    )
    return _load_orthofinder_feature_request(request)
