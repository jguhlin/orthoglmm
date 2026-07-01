"""Pfam/HMMER post-scan annotation helpers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import glob
import hashlib
from importlib.metadata import PackageNotFoundError
import json
import math
from pathlib import Path
from typing import Iterable

import pandas as pd

from orthoglmm.orthofinder_features import (
    _split_genes,
    hog_table_paths,
    orthogroups_table_path,
)
from orthoglmm.provenance import git_state


PFAM_RESULT_COLUMNS = [
    "pfam_coverage",
    "n_genes_with_pfam",
    "top_pfam_ids",
    "top_pfam_names",
    "top_pfam_descriptions",
    "top_pfam_accessions",
    "domain_architecture_consensus",
    "n_domain_architectures",
    "domain_architecture_entropy",
    "top_pfam_clans",
    "top_pfam_clan_names",
]
PFAM_FEATURE_SUMMARY_COLUMNS = ["feature_id", "n_genes", *PFAM_RESULT_COLUMNS]


@dataclass(frozen=True)
class PfamDomainHit:
    protein_id: str
    pfam_id: str
    pfam_accession: str
    ali_from: int
    ali_to: int
    i_evalue: float
    score: float


@dataclass(frozen=True)
class PfamEntry:
    pfam_id: str
    accession: str
    name: str
    description: str
    clan: str
    clan_name: str


def _stable_join(values: Iterable[str]) -> str:
    return ";".join(str(v) for v in values if str(v))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_pfam_domtblout(path: str | Path) -> list[PfamDomainHit]:
    """Parse HMMER ``--domtblout`` from ``hmmscan``.

    The command orientation assumed here is ``hmmscan Pfam-A.hmm proteins.faa``:
    target fields describe the Pfam HMM and query fields describe the protein.
    All reported rows are accepted; v1 expects users to run HMMER with
    ``--cut_ga`` for Pfam gathering-threshold filtering.
    """

    hits: list[PfamDomainHit] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=22)
        if len(parts) < 22:
            continue
        try:
            ali_from = int(parts[17])
            ali_to = int(parts[18])
            i_evalue = float(parts[12])
            score = float(parts[13])
        except ValueError:
            continue
        hits.append(
            PfamDomainHit(
                protein_id=str(parts[3]),
                pfam_id=str(parts[0]),
                pfam_accession=str(parts[1]),
                ali_from=min(ali_from, ali_to),
                ali_to=max(ali_from, ali_to),
                i_evalue=i_evalue,
                score=score,
            )
        )
    return hits


def parse_pfam_hmm_dat(path: str | Path) -> dict[str, PfamEntry]:
    """Parse the small metadata subset needed from ``Pfam-A.hmm.dat``."""

    entries: dict[str, PfamEntry] = {}
    record: dict[str, str] = {}

    def flush() -> None:
        if not record:
            return
        pfam_id = record.get("ID", "")
        accession = record.get("AC", "").split(".", 1)[0]
        if not pfam_id and not accession:
            return
        entry = PfamEntry(
            pfam_id=pfam_id,
            accession=accession,
            name=record.get("ID", pfam_id),
            description=record.get("DE", ""),
            clan=record.get("CL", ""),
            clan_name=record.get("CL", ""),
        )
        if pfam_id:
            entries[pfam_id] = entry
        if accession:
            entries[accession] = entry

    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.rstrip()
        if line == "//":
            flush()
            record = {}
            continue
        if not line.startswith("#=GF "):
            continue
        body = line[5:]
        if not body.strip():
            continue
        parts = body.split(maxsplit=1)
        key = parts[0]
        value = parts[1].strip() if len(parts) > 1 else ""
        if key in {"ID", "AC", "DE", "CL"}:
            record[key] = value
    flush()
    return entries


def _entry_for_hit(hit: PfamDomainHit, entries: dict[str, PfamEntry]) -> PfamEntry:
    accession_base = hit.pfam_accession.split(".", 1)[0]
    return (
        entries.get(hit.pfam_id)
        or entries.get(accession_base)
        or PfamEntry(
            pfam_id=hit.pfam_id,
            accession=accession_base,
            name=hit.pfam_id,
            description="",
            clan="",
            clan_name="",
        )
    )


def protein_architectures(
    hits: list[PfamDomainHit], entries: dict[str, PfamEntry]
) -> dict[str, str]:
    by_protein: dict[str, list[PfamDomainHit]] = defaultdict(list)
    for hit in hits:
        by_protein[hit.protein_id].append(hit)
    architectures: dict[str, str] = {}
    for protein_id, protein_hits in by_protein.items():
        ordered = sorted(
            protein_hits,
            key=lambda h: (h.ali_from, h.ali_to, h.pfam_id, h.pfam_accession),
        )
        architectures[protein_id] = "|".join(
            _entry_for_hit(hit, entries).pfam_id or hit.pfam_id for hit in ordered
        )
    return architectures


def build_orthofinder_feature_gene_map(
    orthofinder_results: str | Path,
) -> dict[str, set[str]]:
    """Build feature-to-gene mapping for flat OGs and HOGs."""

    root = Path(orthofinder_results)
    feature_genes: dict[str, set[str]] = defaultdict(set)

    og_path = orthogroups_table_path(root)
    if og_path is not None:
        og_df = pd.read_csv(og_path, sep="\t", dtype=str).fillna("")
        if not og_df.empty:
            og_col = og_df.columns[0]
            species_cols = [c for c in og_df.columns if c != og_col]
            _add_table_feature_genes(
                feature_genes,
                og_df,
                id_col=og_col,
                species_cols=species_cols,
                feature_prefix=None,
            )

    for path in hog_table_paths(root, levels="all"):
        with path.open("r", encoding="utf-8", newline="") as fh:
            table = pd.read_csv(fh, sep="\t", dtype=str).fillna("")
        if table.empty:
            continue
        id_col = "HOG" if "HOG" in table.columns else table.columns[0]
        ignored = {id_col, "OG"}
        species_cols = [c for c in table.columns if c not in ignored]
        level = path.stem
        _add_table_feature_genes(
            feature_genes,
            table,
            id_col=id_col,
            species_cols=species_cols,
            feature_prefix=f"HOG:{level}:",
        )

    return {key: set(sorted(vals)) for key, vals in sorted(feature_genes.items())}


def _add_table_feature_genes(
    feature_genes: dict[str, set[str]],
    table: pd.DataFrame,
    *,
    id_col: str,
    species_cols: list[str],
    feature_prefix: str | None,
) -> None:
    value_cols = [id_col, *species_cols]
    for values in table[value_cols].itertuples(index=False, name=None):
        raw_feature_id, *gene_cells = values
        feature_id = str(raw_feature_id).strip()
        if not feature_id:
            continue
        if feature_prefix:
            feature_id = f"{feature_prefix}{feature_id}"
        for cell in gene_cells:
            feature_genes[feature_id].update(_split_genes(cell))


def _entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return float(
        -sum((count / total) * math.log2(count / total) for count in counts.values())
    )


def summarize_pfam_for_features(
    *,
    feature_genes: dict[str, set[str]],
    hits: list[PfamDomainHit],
    entries: dict[str, PfamEntry],
) -> pd.DataFrame:
    hits_by_protein: dict[str, list[PfamDomainHit]] = defaultdict(list)
    for hit in hits:
        hits_by_protein[hit.protein_id].append(hit)
    architectures = protein_architectures(hits, entries)

    rows: list[dict[str, object]] = []
    for feature_id, genes in sorted(feature_genes.items()):
        rows.append(
            _feature_pfam_summary_row(
                feature_id=feature_id,
                genes=genes,
                hits_by_protein=hits_by_protein,
                architectures=architectures,
                entries=entries,
            )
        )
    return pd.DataFrame(rows, columns=PFAM_FEATURE_SUMMARY_COLUMNS)


def _feature_pfam_summary_row(
    *,
    feature_id: str,
    genes: set[str],
    hits_by_protein: dict[str, list[PfamDomainHit]],
    architectures: dict[str, str],
    entries: dict[str, PfamEntry],
) -> dict[str, object]:
    genes_sorted = sorted(genes)
    genes_with_hits = [gene for gene in genes_sorted if hits_by_protein.get(gene)]
    feature_hits = [
        hit for gene in genes_sorted for hit in hits_by_protein.get(gene, [])
    ]
    domain_metadata = _domain_metadata(feature_hits, entries)
    top_ids = _top_domain_ids(domain_metadata["counts"])
    arch_counts = Counter(
        architectures[gene] for gene in genes_with_hits if architectures.get(gene)
    )
    gene_count = len(genes_sorted)
    hit_gene_count = len(genes_with_hits)
    return {
        "feature_id": feature_id,
        "n_genes": int(gene_count),
        "pfam_coverage": float(hit_gene_count / gene_count) if gene_count else 0.0,
        "n_genes_with_pfam": int(hit_gene_count),
        "top_pfam_ids": _stable_join(top_ids),
        "top_pfam_names": _stable_join(
            domain_metadata["names"].get(x, x) for x in top_ids
        ),
        "top_pfam_descriptions": _stable_join(
            domain_metadata["descriptions"].get(x, "") for x in top_ids
        ),
        "top_pfam_accessions": _stable_join(
            domain_metadata["accessions"].get(x, "") for x in top_ids
        ),
        "domain_architecture_consensus": _top_architecture(arch_counts),
        "n_domain_architectures": int(len(arch_counts)),
        "domain_architecture_entropy": _entropy(arch_counts),
        "top_pfam_clans": _stable_join(
            domain_metadata["clans"].get(x, "") for x in top_ids
        ),
        "top_pfam_clan_names": _stable_join(
            domain_metadata["clan_names"].get(x, "") for x in top_ids
        ),
    }


def _domain_metadata(
    hits: list[PfamDomainHit], entries: dict[str, PfamEntry]
) -> dict[str, dict[str, str] | Counter[str]]:
    metadata: dict[str, dict[str, str] | Counter[str]] = {
        "counts": Counter(),
        "accessions": {},
        "names": {},
        "descriptions": {},
        "clans": {},
        "clan_names": {},
    }
    for hit in hits:
        entry = _entry_for_hit(hit, entries)
        pfam_id = entry.pfam_id or hit.pfam_id
        counts = metadata["counts"]
        assert isinstance(counts, Counter)
        counts[pfam_id] += 1
        metadata["accessions"][pfam_id] = entry.accession or hit.pfam_accession
        metadata["names"][pfam_id] = entry.name or pfam_id
        metadata["descriptions"][pfam_id] = entry.description
        if entry.clan:
            metadata["clans"][pfam_id] = entry.clan
            metadata["clan_names"][pfam_id] = entry.clan_name or entry.clan
    return metadata


def _top_domain_ids(domain_counts: Counter[str]) -> list[str]:
    return [
        pfam_id
        for pfam_id, _ in sorted(
            domain_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def _top_architecture(arch_counts: Counter[str]) -> str:
    if not arch_counts:
        return ""
    return sorted(arch_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def annotate_results_dataframe(
    df: pd.DataFrame, feature_summary: pd.DataFrame
) -> pd.DataFrame:
    out = df.copy()
    if feature_summary.empty:
        summary = pd.DataFrame(columns=["feature_id", *PFAM_RESULT_COLUMNS])
    else:
        summary = feature_summary[["feature_id", *PFAM_RESULT_COLUMNS]].copy()
    feature_ids = _result_feature_ids(out)
    default_records = [_default_pfam_record() for _ in range(len(out.index))]
    pfam_df = pd.DataFrame(default_records, index=out.index, dtype=object)
    if not summary.empty:
        matched = summary.set_index("feature_id", drop=False).reindex(feature_ids)
        matched.index = out.index
        pfam_df.update(matched[PFAM_RESULT_COLUMNS])
    for col in PFAM_RESULT_COLUMNS:
        out[col] = pfam_df[col].values
    return out


def _result_feature_ids(df: pd.DataFrame) -> pd.Series:
    feature_ids = pd.Series("", index=df.index, dtype=object)
    for col in ("feature_id", "orthogroup_id", "parent_orthogroup_id"):
        if col not in df.columns:
            continue
        values = df[col].fillna("").astype(str).str.strip()
        missing = feature_ids.eq("") & values.ne("")
        feature_ids.loc[missing] = values.loc[missing]
    return feature_ids


def _default_pfam_record() -> dict[str, object]:
    numeric_defaults = {
        "pfam_coverage",
        "n_genes_with_pfam",
        "n_domain_architectures",
        "domain_architecture_entropy",
    }
    return {col: 0 if col in numeric_defaults else "" for col in PFAM_RESULT_COLUMNS}


def _iter_result_csvs(results: Path) -> list[Path]:
    if results.is_file():
        return [results]
    paths = [
        Path(path) for path in glob.glob(str(results / "*.csv")) if Path(path).is_file()
    ]
    return sorted(paths)


def _domain_hits_dataframe(
    hits: list[PfamDomainHit], entries: dict[str, PfamEntry]
) -> pd.DataFrame:
    rows = []
    for hit in hits:
        entry = _entry_for_hit(hit, entries)
        rows.append(
            {
                "protein_id": hit.protein_id,
                "pfam_id": entry.pfam_id or hit.pfam_id,
                "pfam_accession": entry.accession or hit.pfam_accession,
                "pfam_name": entry.name,
                "pfam_description": entry.description,
                "pfam_clan": entry.clan,
                "pfam_clan_name": entry.clan_name,
                "ali_from": hit.ali_from,
                "ali_to": hit.ali_to,
                "i_evalue": hit.i_evalue,
                "score": hit.score,
            }
        )
    return pd.DataFrame(rows)


def annotate_pfam_outputs(
    *,
    results: str | Path,
    orthofinder: str | Path,
    pfam_domtblout: str | Path,
    pfam_hmm_dat: str | Path,
    out: str | Path,
    argv: list[str] | None = None,
) -> dict[str, object]:
    """Annotate result CSV(s) with Pfam domain summaries."""

    results_path = Path(results)
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    result_csvs = _iter_result_csvs(results_path)
    if not result_csvs:
        raise ValueError(f"No result CSV files found: {results_path}")

    entries = parse_pfam_hmm_dat(pfam_hmm_dat)
    hits = parse_pfam_domtblout(pfam_domtblout)
    feature_genes = build_orthofinder_feature_gene_map(orthofinder)
    feature_summary = summarize_pfam_for_features(
        feature_genes=feature_genes,
        hits=hits,
        entries=entries,
    )

    annotated_paths: list[str] = []
    for csv_path in result_csvs:
        df = pd.read_csv(csv_path)
        if not (
            {"feature_id", "orthogroup_id", "parent_orthogroup_id"} & set(df.columns)
        ):
            continue
        annotated = annotate_results_dataframe(df, feature_summary)
        out_csv = out_path / csv_path.name
        annotated.to_csv(out_csv, index=False)
        annotated_paths.append(str(out_csv))

    if not annotated_paths:
        raise ValueError(
            f"No result CSV files with feature_id/orthogroup_id columns found: {results_path}"
        )

    summary_path = out_path / "pfam_feature_summary.csv"
    hits_path = out_path / "pfam_domain_hits.csv"
    provenance_path = out_path / "pfam_annotation_provenance.json"
    feature_summary.to_csv(summary_path, index=False)
    _domain_hits_dataframe(hits, entries).to_csv(hits_path, index=False)
    repo_root = Path(__file__).resolve().parents[1]
    provenance = {
        "stage": "annotate_pfam",
        "argv": argv or [],
        "inputs": {
            "results": str(results_path),
            "orthofinder": str(orthofinder),
            "pfam_domtblout": str(pfam_domtblout),
            "pfam_hmm_dat": str(pfam_hmm_dat),
        },
        "input_hashes": {
            "pfam_domtblout": _file_sha256(Path(pfam_domtblout)),
            "pfam_hmm_dat": _file_sha256(Path(pfam_hmm_dat)),
        },
        "outputs": {
            "annotated_results": annotated_paths,
            "feature_summary": str(summary_path),
            "domain_hits": str(hits_path),
        },
        "orthoglmm_version": _orthoglmm_version(),
        "git_commit": git_state(repo_root).get("head"),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {
        "feature_summary": str(summary_path),
        "domain_hits": str(hits_path),
        "provenance": str(provenance_path),
        "annotated_results": annotated_paths,
    }


def _orthoglmm_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("orthoglmm")
    except PackageNotFoundError:
        return None
