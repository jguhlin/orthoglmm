"""Similarity-derived OG meta-family feature construction."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from pandas.errors import EmptyDataError
import pandas as pd

from orthoglmm.orthofinder_features import (
    _split_genes,
    orthogroup_counts_path,
    orthogroups_table_path,
)


@dataclass(frozen=True)
class ProteinRecord:
    gene_id: str
    sequence: str
    header: str


@dataclass(frozen=True)
class RepresentativeRecord:
    og_id: str
    gene_id: str
    length: int
    rank: int
    n_genes_in_og: int
    n_proteins_found: int


@dataclass(frozen=True)
class OgLink:
    query_og: str
    target_og: str
    weight: float
    max_bitscore: float
    best_query: str
    best_target: str
    evalue: float
    query_coverage: float
    target_coverage: float


def parse_fasta(path: str | Path) -> dict[str, ProteinRecord]:
    records: dict[str, ProteinRecord] = {}
    header: str | None = None
    chunks: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                _store_fasta_record(records, header, chunks)
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        _store_fasta_record(records, header, chunks)
    return records


def _store_fasta_record(
    records: dict[str, ProteinRecord], header: str, chunks: list[str]
) -> None:
    gene_id = header.split()[0]
    sequence = "".join(chunks).replace("*", "")
    records[gene_id] = ProteinRecord(gene_id=gene_id, sequence=sequence, header=header)


def read_orthogroup_genes(orthofinder: str | Path) -> dict[str, list[str]]:
    path = orthogroups_table_path(orthofinder)
    if path is None:
        raise FileNotFoundError(f"Could not find Orthogroups.tsv under {orthofinder}")
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    og_col = df.columns[0]
    species_cols = [col for col in df.columns if col != og_col]
    out: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        og_id = str(row[og_col]).strip()
        if not og_id:
            continue
        genes: list[str] = []
        for col in species_cols:
            genes.extend(_split_genes(row[col]))
        out[og_id] = sorted(dict.fromkeys(genes))
    return out


def select_og_representatives(
    orthofinder: str | Path,
    proteins: str | Path,
    *,
    small_og_threshold: int = 20,
    large_representatives: int = 5,
    min_length: int = 30,
) -> tuple[list[RepresentativeRecord], dict[str, ProteinRecord], pd.DataFrame]:
    og_genes = read_orthogroup_genes(orthofinder)
    protein_map = parse_fasta(proteins)
    reps: list[RepresentativeRecord] = []
    missing_rows: list[dict[str, object]] = []
    for og_id, genes in sorted(og_genes.items()):
        found = [
            protein_map[gene]
            for gene in genes
            if gene in protein_map and len(protein_map[gene].sequence) >= min_length
        ]
        missing = [gene for gene in genes if gene not in protein_map]
        for gene in missing:
            missing_rows.append({"orthogroup_id": og_id, "gene_id": gene})
        if not found:
            continue
        n_keep = (
            1 if len(genes) < int(small_og_threshold) else int(large_representatives)
        )
        ranked = sorted(found, key=lambda rec: (-len(rec.sequence), rec.gene_id))[
            :n_keep
        ]
        for rank, rec in enumerate(ranked, start=1):
            reps.append(
                RepresentativeRecord(
                    og_id=og_id,
                    gene_id=rec.gene_id,
                    length=len(rec.sequence),
                    rank=rank,
                    n_genes_in_og=len(genes),
                    n_proteins_found=len(found),
                )
            )
    return reps, protein_map, pd.DataFrame(missing_rows)


def write_og_representatives(
    *,
    orthofinder: str | Path,
    proteins: str | Path,
    out: str | Path,
    small_og_threshold: int = 20,
    large_representatives: int = 5,
    min_length: int = 30,
) -> dict[str, Path]:
    reps, protein_map, missing = select_og_representatives(
        orthofinder,
        proteins,
        small_og_threshold=small_og_threshold,
        large_representatives=large_representatives,
        min_length=min_length,
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rep in reps:
            seq = protein_map[rep.gene_id].sequence
            fh.write(f">{rep.og_id}|{rep.gene_id}\n")
            for start in range(0, len(seq), 80):
                fh.write(seq[start : start + 80] + "\n")
    sidecar = out_path.with_suffix(".tsv")
    pd.DataFrame([rep.__dict__ for rep in reps]).to_csv(sidecar, sep="\t", index=False)
    missing_path = out_path.with_suffix(".missing.tsv")
    missing.to_csv(missing_path, sep="\t", index=False)
    return {"fasta": out_path, "metadata": sidecar, "missing": missing_path}


def _og_from_rep_id(value: str) -> str:
    return str(value).split("|", 1)[0]


def _gene_from_rep_id(value: str) -> str:
    parts = str(value).split("|", 1)
    return parts[1] if len(parts) == 2 else str(value)


def _coverage_value(value: object) -> float:
    cov = float(value)
    if cov > 1.0:
        cov /= 100.0
    return cov


def parse_mmseqs_hits(
    path: str | Path,
    *,
    evalue_max: float = 1e-5,
    bitscore_min: float = 50.0,
    query_coverage_min: float = 0.4,
    target_coverage_min: float = 0.4,
) -> pd.DataFrame:
    names = [
        "query",
        "target",
        "evalue",
        "bitscore",
        "query_coverage",
        "target_coverage",
        "query_length",
        "target_length",
    ]
    try:
        df = pd.read_csv(path, sep="\t", names=names, comment="#")
    except EmptyDataError:
        return pd.DataFrame(columns=names)
    if df.empty:
        return pd.DataFrame(columns=names)
    numeric_cols = [
        "evalue",
        "bitscore",
        "query_coverage",
        "target_coverage",
        "query_length",
        "target_length",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["query_coverage"] = df["query_coverage"].map(_coverage_value)
    df["target_coverage"] = df["target_coverage"].map(_coverage_value)
    df = df.dropna(subset=numeric_cols)
    df["query_og"] = df["query"].map(_og_from_rep_id)
    df["target_og"] = df["target"].map(_og_from_rep_id)
    mask = (
        (df["query_og"] != df["target_og"])
        & (df["query"] != df["target"])
        & (df["evalue"] <= float(evalue_max))
        & (df["bitscore"] >= float(bitscore_min))
        & (df["query_coverage"] >= float(query_coverage_min))
        & (df["target_coverage"] >= float(target_coverage_min))
    )
    return df.loc[mask].copy()


def aggregate_og_links(hits: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if hits.empty:
        return pd.DataFrame(
            columns=[
                "query_og",
                "target_og",
                "weight",
                "max_bitscore",
                "best_query",
                "best_target",
                "evalue",
                "query_coverage",
                "target_coverage",
            ]
        )
    work = hits.copy()
    work["og_a"] = work[["query_og", "target_og"]].min(axis=1)
    work["og_b"] = work[["query_og", "target_og"]].max(axis=1)
    denom = work[["query_length", "target_length"]].max(axis=1).clip(lower=1.0)
    work["weight"] = work["bitscore"] / denom
    for (og_a, og_b), sub in work.groupby(["og_a", "og_b"], sort=True):
        best = sub.sort_values(
            ["weight", "bitscore", "query_coverage", "target_coverage"],
            ascending=[False, False, False, False],
        ).iloc[0]
        rows.append(
            {
                "query_og": og_a,
                "target_og": og_b,
                "weight": float(best["weight"]),
                "max_bitscore": float(sub["bitscore"].max()),
                "best_query": str(best["query"]),
                "best_target": str(best["target"]),
                "evalue": float(best["evalue"]),
                "query_coverage": float(best["query_coverage"]),
                "target_coverage": float(best["target_coverage"]),
            }
        )
    return (
        pd.DataFrame(rows).sort_values(["query_og", "target_og"]).reset_index(drop=True)
    )


def run_mmseqs_build_links(
    *,
    og_reps: str | Path,
    out: str | Path,
    mmseqs: str = "mmseqs",
    evalue_max: float = 1e-5,
    bitscore_min: float = 50.0,
    query_coverage_min: float = 0.4,
    target_coverage_min: float = 0.4,
    tmp_dir: str | Path | None = None,
) -> Path:
    if shutil.which(mmseqs) is None:
        raise FileNotFoundError(f"MMseqs2 binary not found: {mmseqs}")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        raw = Path(tmp) / "mmseqs_hits.tsv"
        cmd = [
            mmseqs,
            "easy-search",
            str(og_reps),
            str(og_reps),
            str(raw),
            str(Path(tmp) / "tmp"),
            "-e",
            str(float(evalue_max)),
            "--format-output",
            "query,target,evalue,bits,qcov,tcov,qlen,tlen",
        ]
        subprocess.run(cmd, check=True)
        hits = parse_mmseqs_hits(
            raw,
            evalue_max=evalue_max,
            bitscore_min=bitscore_min,
            query_coverage_min=query_coverage_min,
            target_coverage_min=target_coverage_min,
        )
    aggregate_og_links(hits).to_csv(out_path, sep="\t", index=False)
    return out_path


def read_og_links(path: str | Path) -> pd.DataFrame:
    links = pd.read_csv(path, sep="\t")
    required = {"query_og", "target_og", "weight"}
    missing = sorted(required.difference(links.columns))
    if missing:
        raise ValueError(f"OG link table lacks required columns: {missing}")
    return links


def parse_mcl_clusters(path: str | Path) -> list[list[str]]:
    clusters: list[list[str]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        members = sorted({token for token in raw.strip().split() if token})
        if members:
            clusters.append(members)
    return sorted(clusters, key=lambda vals: (-len(vals), vals))


def write_meta_family_table(
    *,
    clusters: list[list[str]],
    links: pd.DataFrame,
    out: str | Path,
    inflation: float = 2.0,
    include_singletons: bool = False,
    large_cluster_threshold: int = 50,
) -> Path:
    edge_map: dict[tuple[str, str], float] = {}
    for row in links.itertuples(index=False):
        a, b = sorted([str(row.query_og), str(row.target_og)])
        edge_map[(a, b)] = float(row.weight)
    rows: list[dict[str, object]] = []
    idx = 1
    for members in clusters:
        if len(members) <= 1 and not include_singletons:
            continue
        weights = [
            weight
            for (a, b), weight in edge_map.items()
            if a in members and b in members
        ]
        rows.append(
            {
                "meta_family_id": f"MF{idx:07d}",
                "member_ogs": ";".join(members),
                "n_member_ogs": int(len(members)),
                "n_edges": int(len(weights)),
                "mean_edge_weight": (
                    float(sum(weights) / len(weights)) if weights else 0.0
                ),
                "max_edge_weight": float(max(weights)) if weights else 0.0,
                "clustering_inflation": float(inflation),
                "representatives_per_og": "",
                "mmseqs_params": "",
                "large_cluster": bool(len(members) > int(large_cluster_threshold)),
                "low_coverage_edges": False,
                "single_domain_driven": False,
                "many_multidomain_members": False,
            }
        )
        idx += 1
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    return out_path


def run_mcl_cluster_links(
    *,
    links: str | Path,
    out: str | Path,
    mcl: str = "mcl",
    inflation: float = 2.0,
    include_singletons: bool = False,
    tmp_dir: str | Path | None = None,
) -> Path:
    if shutil.which(mcl) is None:
        raise FileNotFoundError(f"MCL binary not found: {mcl}")
    link_df = read_og_links(links)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        abc = Path(tmp) / "og_links.abc"
        raw_clusters = Path(tmp) / "mcl_clusters.txt"
        with abc.open("w", encoding="utf-8") as fh:
            for row in link_df.itertuples(index=False):
                fh.write(f"{row.query_og}\t{row.target_og}\t{float(row.weight):.12g}\n")
        subprocess.run(
            [
                mcl,
                str(abc),
                "--abc",
                "-I",
                str(float(inflation)),
                "-o",
                str(raw_clusters),
            ],
            check=True,
        )
        clusters = parse_mcl_clusters(raw_clusters)
    return write_meta_family_table(
        clusters=clusters,
        links=link_df,
        out=out,
        inflation=inflation,
        include_singletons=include_singletons,
    )


def _members(value: object) -> list[str]:
    return [token for token in str(value).split(";") if token]


def _pfam_overlay_for_members(
    members: list[str], pfam_summary: pd.DataFrame | None
) -> dict[str, object]:
    if pfam_summary is None or pfam_summary.empty:
        return {
            "dominant_pfam": "",
            "pfam_consistency": "",
            "single_domain_driven": False,
            "many_multidomain_members": False,
        }
    pfam = pfam_summary.set_index("feature_id", drop=False)
    tops: list[str] = []
    multidomain = 0
    for og in members:
        if og not in pfam.index:
            continue
        row = pfam.loc[og]
        top = str(row.get("top_pfam_ids", "")).split(";", 1)[0]
        if top:
            tops.append(top)
        arch = str(row.get("domain_architecture_consensus", ""))
        if "|" in arch:
            multidomain += 1
    if not tops:
        return {
            "dominant_pfam": "",
            "pfam_consistency": 0.0,
            "single_domain_driven": False,
            "many_multidomain_members": False,
        }
    counts = Counter(tops)
    dominant, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    consistency = count / len(members)
    return {
        "dominant_pfam": dominant,
        "pfam_consistency": float(consistency),
        "single_domain_driven": bool(consistency >= 0.8),
        "many_multidomain_members": bool(multidomain / max(len(members), 1) >= 0.5),
    }


def make_meta_feature_matrices(
    *,
    orthofinder: str | Path,
    meta_families: str | Path,
    out: str | Path,
    pfam_feature_summary: str | Path | None = None,
) -> dict[str, Path]:
    counts_path = orthogroup_counts_path(orthofinder)
    if counts_path is None:
        raise FileNotFoundError(
            f"Could not find Orthogroups.GeneCount.tsv under {orthofinder}"
        )
    count_df = pd.read_csv(counts_path, sep="\t")
    og_col = count_df.columns[0]
    count_df[og_col] = count_df[og_col].astype(str)
    species_cols = [
        col for col in count_df.columns if col != og_col and str(col).lower() != "total"
    ]
    counts_by_og = (
        count_df.set_index(og_col)[species_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )
    mf = pd.read_csv(meta_families, sep="\t", dtype=str).fillna("")
    pfam_summary = pd.read_csv(pfam_feature_summary) if pfam_feature_summary else None

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrices = {
        "meta_family_presence": [],
        "meta_family_copy_burden": [],
        "meta_family_diversity": [],
    }
    metadata_rows: list[dict[str, object]] = []
    for _, row in mf.iterrows():
        mf_id = str(row["meta_family_id"])
        members = _members(row["member_ogs"])
        present_members = [og for og in members if og in counts_by_og.index]
        if not present_members:
            continue
        sub = counts_by_og.loc[present_members]
        copy = sub.sum(axis=0)
        presence = (copy > 0).astype(int)
        diversity = (sub > 0).sum(axis=0)
        matrices["meta_family_presence"].append(
            {"feature_id": mf_id, **presence.to_dict()}
        )
        matrices["meta_family_copy_burden"].append(
            {"feature_id": mf_id, **copy.to_dict()}
        )
        matrices["meta_family_diversity"].append(
            {"feature_id": mf_id, **diversity.to_dict()}
        )
        overlay = _pfam_overlay_for_members(members, pfam_summary)
        metadata_rows.append(
            {
                "feature_id": mf_id,
                "meta_family_id": mf_id,
                "member_ogs": ";".join(members),
                "n_member_ogs": int(row.get("n_member_ogs") or len(members)),
                "n_edges": int(float(row.get("n_edges") or 0)),
                "mean_edge_weight": float(row.get("mean_edge_weight") or 0.0),
                "max_edge_weight": float(row.get("max_edge_weight") or 0.0),
                "clustering_inflation": float(row.get("clustering_inflation") or 0.0),
                "representatives_per_og": row.get("representatives_per_og", ""),
                "mmseqs_params": row.get("mmseqs_params", ""),
                "large_cluster": str(row.get("large_cluster", "")).lower() == "true",
                "low_coverage_edges": str(row.get("low_coverage_edges", "")).lower()
                == "true",
                **overlay,
            }
        )

    outputs: dict[str, Path] = {}
    meta_base = pd.DataFrame(metadata_rows)
    for feature_type, rows in matrices.items():
        matrix_path = out_dir / f"{feature_type}.tsv"
        metadata_path = out_dir / f"{feature_type}_metadata.tsv"
        matrix = pd.DataFrame(rows, columns=["feature_id", *species_cols])
        matrix.to_csv(matrix_path, sep="\t", index=False)
        meta = meta_base.copy()
        meta["feature_type"] = feature_type
        meta.to_csv(metadata_path, sep="\t", index=False)
        outputs[f"{feature_type}_matrix"] = matrix_path
        outputs[f"{feature_type}_metadata"] = metadata_path
    manifest = {
        "orthofinder": str(orthofinder),
        "meta_families": str(meta_families),
        "pfam_feature_summary": str(pfam_feature_summary or ""),
        "n_meta_families": int(len(meta_base)),
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    manifest_path = out_dir / "meta_features_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs["manifest"] = manifest_path
    return outputs
