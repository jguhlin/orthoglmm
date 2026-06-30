#!/usr/bin/env python
"""Trace calibrated OrthoGLMM candidates to Swiss-Prot hits."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


NIF_RE = re.compile(
    r"\b(nif[a-z0-9_-]*|vnf[a-z0-9_-]*|anf[a-z0-9_-]*|nitrogenase|dinitrogenase|molybdenum[- ]iron|MoFe)\b",
    re.IGNORECASE,
)
HIT_COLUMNS = [
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "qcovhsp",
    "scovhsp",
    "bitscore",
    "evalue",
    "stitle",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--feature-metadata", required=True, type=Path)
    p.add_argument("--feature-matrix", required=True, type=Path)
    p.add_argument("--phenotype-file", required=True, type=Path)
    p.add_argument("--trait", default="diazotrophy")
    p.add_argument("--swissprot-db", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--q-threshold", type=float, default=0.05)
    p.add_argument("--top-n", type=int, default=200)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-target-seqs", type=int, default=5)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _source_orthofinder_root(feature_metadata: Path) -> Path:
    md = pd.read_csv(feature_metadata, sep="\t", nrows=1)
    if "source_file" not in md.columns or md.empty:
        raise ValueError(f"Cannot derive OrthoFinder source from {feature_metadata}")
    return Path(str(md.loc[0, "source_file"])).parent.parent


def _read_results(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    og = pd.read_csv(run_root / "og/calibrated_genome_wide_stats.csv", low_memory=False)
    mp = pd.read_csv(
        run_root / "meta_family/presence/calibrated_genome_wide_stats.csv",
        low_memory=False,
    )
    mc = pd.read_csv(
        run_root / "meta_family/copy_burden/calibrated_genome_wide_stats.csv",
        low_memory=False,
    )
    return og, mp, mc


def _candidate_ogs(
    og: pd.DataFrame,
    meta_presence: pd.DataFrame,
    meta_copy: pd.DataFrame,
    *,
    q_threshold: float,
    top_n: int,
) -> set[str]:
    candidates: set[str] = set()
    ranked = og.sort_values(["empirical_q", "wald_p"], na_position="last")
    candidates.update(ranked.head(top_n)["feature_id"].astype(str))
    candidates.update(
        og.loc[og["empirical_q"] <= q_threshold, "feature_id"].astype(str)
    )
    for df in (meta_presence, meta_copy):
        sig = df.loc[df["empirical_q"] <= q_threshold]
        if top_n:
            sig = pd.concat(
                [
                    sig,
                    df.sort_values(["empirical_q", "wald_p"]).head(min(top_n, len(df))),
                ],
                ignore_index=True,
            ).drop_duplicates("feature_id")
        for member_ogs in (
            sig.get("member_ogs", pd.Series(dtype=str)).dropna().astype(str)
        ):
            candidates.update(x.strip() for x in member_ogs.split(";") if x.strip())
    return candidates


def _write_candidate_fasta(
    orthofinder_root: Path, candidate_ogs: set[str], out_fasta: Path
) -> tuple[int, int]:
    seq_dir = orthofinder_root / "Orthogroup_Sequences"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    n_ogs = 0
    n_seqs = 0
    with out_fasta.open("w", encoding="utf-8") as out:
        for og_id in sorted(candidate_ogs):
            path = seq_dir / f"{og_id}.fa"
            if not path.exists():
                continue
            n_ogs += 1
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith(">"):
                        n_seqs += 1
                        gene = line[1:].strip().split()[0]
                        out.write(f">{og_id}|{gene}\n")
                    else:
                        out.write(line)
    return n_ogs, n_seqs


def _run_diamond(args: argparse.Namespace, query_fasta: Path, out_tsv: Path) -> None:
    if out_tsv.exists() and out_tsv.stat().st_size > 0 and not args.force:
        return
    cmd = [
        "diamond",
        "blastp",
        "--query",
        str(query_fasta),
        "--db",
        str(args.swissprot_db),
        "--out",
        str(out_tsv),
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "pident",
        "length",
        "qcovhsp",
        "scovhsp",
        "bitscore",
        "evalue",
        "stitle",
        "--max-target-seqs",
        str(args.max_target_seqs),
        "--threads",
        str(args.threads),
        "--sensitive",
    ]
    subprocess.run(cmd, check=True)


def _parse_swissprot_title(title: str) -> tuple[str, str, str]:
    product = str(title).split(" OS=", 1)[0].strip()
    organism = ""
    match = re.search(r"\bOS=(.*?)(?:\sOX=|\sGN=|\sPE=|\sSV=|$)", str(title))
    if match:
        organism = match.group(1).strip()
    accession = ""
    if "|" in product:
        parts = product.split("|", 2)
        if len(parts) >= 2:
            accession = parts[1]
        if len(parts) == 3:
            product = parts[2].strip()
    return accession, product, organism


def _load_hits(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=HIT_COLUMNS + ["orthogroup_id", "gene_id"])
    hits = _read_hits_table(path)
    _ensure_query_id_columns(hits)
    _ensure_swissprot_title_columns(hits)
    hits["nif_keyword"] = (
        hits["stitle"].fillna("").map(lambda x: bool(NIF_RE.search(str(x))))
    )
    return hits


def _read_hits_table(path: Path) -> pd.DataFrame:
    first = path.open(encoding="utf-8").readline().rstrip("\n").split("\t")
    if first and first[0] == "qseqid":
        return pd.read_csv(path, sep="\t", low_memory=False)
    return pd.read_csv(path, sep="\t", names=HIT_COLUMNS)


def _ensure_query_id_columns(hits: pd.DataFrame) -> None:
    if "orthogroup_id" not in hits.columns or "gene_id" not in hits.columns:
        split = hits["qseqid"].astype(str).str.split("|", n=1, expand=True)
        hits["orthogroup_id"] = split[0]
        hits["gene_id"] = split[1] if split.shape[1] > 1 else ""


def _ensure_swissprot_title_columns(hits: pd.DataFrame) -> None:
    if not {"swissprot_accession", "swissprot_product", "swissprot_organism"}.issubset(
        hits.columns
    ):
        parsed = hits["stitle"].map(_parse_swissprot_title)
        hits["swissprot_accession"] = [x[0] for x in parsed]
        hits["swissprot_product"] = [x[1] for x in parsed]
        hits["swissprot_organism"] = [x[2] for x in parsed]


def _consensus_hits(hits: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if hits.empty:
        return pd.DataFrame()
    best = hits.sort_values(["orthogroup_id", "bitscore"], ascending=[True, False])
    for og_id, group in best.groupby("orthogroup_id", sort=True):
        top = group.iloc[0]
        product_counts = Counter(group["swissprot_product"].dropna().astype(str))
        product, count = product_counts.most_common(1)[0] if product_counts else ("", 0)
        rows.append(
            {
                "feature_id": og_id,
                "n_swissprot_hits": int(len(group)),
                "n_hit_genes": int(group["gene_id"].nunique()),
                "best_swissprot_accession": top.get("swissprot_accession", ""),
                "best_swissprot_product": top.get("swissprot_product", ""),
                "best_swissprot_organism": top.get("swissprot_organism", ""),
                "best_pident": float(top.get("pident", np.nan)),
                "best_qcovhsp": float(top.get("qcovhsp", np.nan)),
                "best_bitscore": float(top.get("bitscore", np.nan)),
                "consensus_product": product,
                "consensus_product_hit_count": int(count),
                "nif_keyword_hit_count": int(group["nif_keyword"].sum()),
                "nif_keyword": bool(group["nif_keyword"].any()),
                "best_nif_keyword": bool(
                    NIF_RE.search(str(top.get("swissprot_product", "")))
                ),
                "high_confidence_nif": bool(
                    NIF_RE.search(str(top.get("swissprot_product", "")))
                    and float(top.get("pident", 0.0)) >= 70.0
                    and float(top.get("qcovhsp", 0.0)) >= 80.0
                ),
            }
        )
    return pd.DataFrame(rows)


def _phenotype_sets(path: Path, trait: str) -> tuple[set[str], set[str]]:
    pheno = pd.read_csv(path, sep="\t")
    if trait not in pheno.columns:
        raise ValueError(f"Trait {trait!r} not found in {path}")
    species_col = "Species" if "Species" in pheno.columns else pheno.columns[0]
    vals = dict(zip(pheno[species_col].astype(str), pheno[trait].astype(int)))
    return {k for k, v in vals.items() if v == 1}, {
        k for k, v in vals.items() if v == 0
    }


def _stream_feature_summaries(
    feature_matrix: Path, feature_ids: set[str], pos: set[str], neg: set[str]
) -> pd.DataFrame:
    rows = []
    with feature_matrix.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            fid = row["feature_id"]
            if fid not in feature_ids:
                continue
            pos_vals = np.array([float(row.get(sp) or 0.0) for sp in pos], dtype=float)
            neg_vals = np.array([float(row.get(sp) or 0.0) for sp in neg], dtype=float)
            rows.append(
                {
                    "feature_id": fid,
                    "positive_carriers": int((pos_vals > 0).sum()),
                    "negative_carriers": int((neg_vals > 0).sum()),
                    "positive_mean_copy": (
                        float(pos_vals.mean()) if len(pos_vals) else np.nan
                    ),
                    "negative_mean_copy": (
                        float(neg_vals.mean()) if len(neg_vals) else np.nan
                    ),
                }
            )
            if len(rows) == len(feature_ids):
                break
    return pd.DataFrame(rows)


def _direction_label(row: pd.Series) -> str:
    effect = row.get("effect", np.nan)
    try:
        effect_f = float(effect)
    except (TypeError, ValueError):
        effect_f = np.nan
    mode = str(row.get("test_mode", row.get("feature_type", "feature")))
    if not np.isfinite(effect_f):
        return "unknown"
    if effect_f > 0:
        return f"{mode}_higher_in_trait_positive"
    if effect_f < 0:
        return f"{mode}_lower_in_trait_positive"
    return "no_direction"


def _orthogroup_trace(
    og: pd.DataFrame,
    feature_summary: pd.DataFrame,
    consensus: pd.DataFrame,
    candidates: set[str],
) -> pd.DataFrame:
    og_best = og.sort_values(["feature_id", "empirical_q", "wald_p"]).drop_duplicates(
        ["feature_id"], keep="first"
    )
    keep_cols = [
        "feature_id",
        "test_mode",
        "feature_type",
        "effect",
        "direction",
        "wald_p",
        "empirical_p",
        "empirical_q",
        "fdr",
        "feature_prevalence",
        "copy_number_mean",
    ]
    keep_cols = [col for col in keep_cols if col in og_best.columns]
    trace = og_best[keep_cols].copy()
    trace["direction_interpretation"] = trace.apply(_direction_label, axis=1)
    trace = trace.merge(feature_summary, on="feature_id", how="left")
    trace = trace.merge(consensus, on="feature_id", how="left")
    trace = trace.loc[trace["feature_id"].isin(candidates)]
    return trace.sort_values(["empirical_q", "wald_p"], na_position="last")


def _nif_keyword_mask(trace: pd.DataFrame) -> pd.Series:
    if "nif_keyword" not in trace.columns:
        return pd.Series(False, index=trace.index)
    return trace["nif_keyword"].map(lambda x: bool(x) if pd.notna(x) else False)


def _meta_family_trace_rows(
    scan_label: str, df: pd.DataFrame, args: argparse.Namespace, consensus_by_og
) -> list[dict]:
    selected = df.sort_values(["empirical_q", "wald_p"]).copy()
    selected = selected.loc[
        (selected["empirical_q"] <= args.q_threshold)
        | (np.arange(len(selected)) < args.top_n)
    ]
    rows = []
    for row in selected.to_dict("records"):
        member_ogs = [
            token.strip()
            for token in str(row.get("member_ogs", "")).split(";")
            if token.strip()
        ]
        products, nif_count = _member_product_summary(member_ogs, consensus_by_og)
        common = Counter(product for product in products if product).most_common(3)
        rows.append(
            {
                "feature_id": row.get("feature_id"),
                "scan": scan_label,
                "effect": row.get("effect"),
                "direction": row.get("direction"),
                "direction_interpretation": _direction_label(pd.Series(row)),
                "wald_p": row.get("wald_p"),
                "empirical_p": row.get("empirical_p"),
                "empirical_q": row.get("empirical_q"),
                "fdr": row.get("fdr"),
                "member_ogs": ";".join(member_ogs),
                "n_member_ogs": len(member_ogs),
                "n_member_ogs_with_swissprot": len(products),
                "n_member_ogs_with_nif_keyword": nif_count,
                "top_member_products": "; ".join(f"{p} ({n})" for p, n in common),
            }
        )
    return rows


def _member_product_summary(
    member_ogs: list[str], consensus_by_og
) -> tuple[list[str], int]:
    products = []
    nif_count = 0
    for og_id in member_ogs:
        if consensus_by_og.empty or og_id not in consensus_by_og.index:
            continue
        rec = consensus_by_og.loc[og_id]
        products.append(str(rec.get("consensus_product", "")))
        nif_count += int(bool(rec.get("nif_keyword", False)))
    return products, nif_count


def _write_meta_family_trace(
    args: argparse.Namespace,
    meta_presence: pd.DataFrame,
    meta_copy: pd.DataFrame,
    consensus: pd.DataFrame,
) -> None:
    consensus_by_og = (
        consensus.set_index("feature_id") if not consensus.empty else pd.DataFrame()
    )
    rows = []
    rows.extend(
        _meta_family_trace_rows("meta_presence", meta_presence, args, consensus_by_og)
    )
    rows.extend(
        _meta_family_trace_rows("meta_copy_burden", meta_copy, args, consensus_by_og)
    )
    pd.DataFrame(rows).to_csv(
        args.outdir / "meta_family_swissprot_trace.tsv", sep="\t", index=False
    )


def _trace_summary(
    *,
    args: argparse.Namespace,
    orthofinder_root: Path,
    candidates: set[str],
    n_ogs: int,
    n_seqs: int,
    hits: pd.DataFrame,
    consensus: pd.DataFrame,
    trace: pd.DataFrame,
    nif_trace: pd.DataFrame,
    trace_path: Path,
) -> dict:
    return {
        "orthofinder_root": str(orthofinder_root),
        "swissprot_db": str(args.swissprot_db),
        "q_threshold": args.q_threshold,
        "top_n": args.top_n,
        "candidate_ogs": len(candidates),
        "candidate_ogs_with_sequence": n_ogs,
        "candidate_sequences": n_seqs,
        "swissprot_hit_rows": int(len(hits)),
        "orthogroups_with_swissprot_hits": (
            int(consensus["feature_id"].nunique()) if not consensus.empty else 0
        ),
        "orthogroups_with_nif_keyword": (
            int(nif_trace["feature_id"].nunique()) if not nif_trace.empty else 0
        ),
        "orthogroups_with_high_confidence_nif": _high_confidence_nif_count(trace),
        "trace_table": str(trace_path),
        "nif_trace_table": str(args.outdir / "nif_keyword_swissprot_trace.tsv"),
    }


def _high_confidence_nif_count(trace: pd.DataFrame) -> int:
    if "high_confidence_nif" not in trace.columns:
        return 0
    return int(
        trace["high_confidence_nif"]
        .map(lambda x: bool(x) if pd.notna(x) else False)
        .sum()
    )


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    orthofinder_root = _source_orthofinder_root(args.feature_metadata)
    og, meta_presence, meta_copy = _read_results(args.run_root)
    candidates = _candidate_ogs(
        og,
        meta_presence,
        meta_copy,
        q_threshold=args.q_threshold,
        top_n=args.top_n,
    )

    query_fasta = args.outdir / "candidate_orthogroup_sequences.fa"
    n_ogs, n_seqs = _write_candidate_fasta(orthofinder_root, candidates, query_fasta)
    hits_tsv = args.outdir / "swissprot_hits_by_protein.tsv"
    _run_diamond(args, query_fasta, hits_tsv)

    hits = _load_hits(hits_tsv)
    consensus = _consensus_hits(hits)
    pos, neg = _phenotype_sets(args.phenotype_file, args.trait)
    feature_summary = _stream_feature_summaries(
        args.feature_matrix, candidates, pos, neg
    )

    trace = _orthogroup_trace(og, feature_summary, consensus, candidates)

    trace_path = args.outdir / "orthogroup_swissprot_trace.tsv"
    trace.to_csv(trace_path, sep="\t", index=False)
    if not hits.empty:
        hits.to_csv(hits_tsv, sep="\t", index=False)

    nif_trace = trace.loc[_nif_keyword_mask(trace)].copy()
    nif_trace.to_csv(
        args.outdir / "nif_keyword_swissprot_trace.tsv", sep="\t", index=False
    )

    _write_meta_family_trace(args, meta_presence, meta_copy, consensus)

    summary = _trace_summary(
        args=args,
        orthofinder_root=orthofinder_root,
        candidates=candidates,
        n_ogs=n_ogs,
        n_seqs=n_seqs,
        hits=hits,
        consensus=consensus,
        trace=trace,
        nif_trace=nif_trace,
        trace_path=trace_path,
    )
    (args.outdir / "swissprot_trace_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
