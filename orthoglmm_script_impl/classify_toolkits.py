#!/usr/bin/env python3
"""Classify associated orthogroups by breadth of evolutionary signal.

This is a post-hoc interpretation layer for calibrated OrthoGLMM scans. It
does not replace calibration; it asks whether a statistically associated OG is
broadly eusocial, clade-specific, or fixed in one clade while segregating in
another.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orthoglmm.matrix_store import MatrixStore
from orthoglmm.pipeline_io import load_prep_bundle
from orthoglmm.statistics import bh_fdr, mannwhitneyu_greater


DEFAULT_CLADES = ("Formicidae", "Apidae", "Halictidae", "Vespidae")
NODE_FDR_COLUMNS = ("node_fdr", "fdr_bh", "emp_fdr_bh", "iso_fdr_bh", "q_value")


def _clean_species(values: Iterable[object]) -> list[str]:
    return [str(v).strip() for v in values]


def _safe_ratio(num: float, den: float) -> float:
    if den == 0:
        return math.inf if num > 0 else math.nan
    return float(num) / float(den)


def _top_ogs(
    df: pd.DataFrame, top_n: int, fdr_threshold: float | None = None
) -> list[str]:
    """Return unique top OGs ranked by maximum absolute z-score."""

    if "z_score" not in df.columns:
        raise ValueError("calibrated stats must include z_score")
    d = df.copy()
    d["abs_z"] = np.abs(pd.to_numeric(d["z_score"], errors="coerce"))
    if fdr_threshold is not None and "fdr" in d.columns:
        fdr = pd.to_numeric(d["fdr"], errors="coerce")
        d = d.loc[fdr <= float(fdr_threshold)].copy()
    if d.empty:
        return []
    ranked = (
        d.groupby("orthogroup_id", as_index=False)
        .agg(
            min_fdr=(
                ("fdr", lambda x: pd.to_numeric(x, errors="coerce").min())
                if "fdr" in d.columns
                else ("abs_z", "min")
            ),
            max_abs_z=("abs_z", "max"),
        )
        .sort_values(
            ["max_abs_z", "min_fdr", "orthogroup_id"], ascending=[False, True, True]
        )
        .head(int(top_n))
    )
    return ranked["orthogroup_id"].astype(str).tolist()


def _global_stats(df: pd.DataFrame, og: str) -> dict[str, object]:
    out: dict[str, object] = {}
    sub = df.loc[df["orthogroup_id"].astype(str).eq(str(og))]
    if sub.empty or "test_mode" not in sub.columns:
        return out
    alias_prefix = {
        "presence_absence": "global_pa_",
        "copy_number": "global_cn_",
    }
    for mode in sorted(sub["test_mode"].dropna().astype(str).unique()):
        prefix = f"global_{_mode_prefix(mode)}_"
        m = sub.loc[sub["test_mode"].astype(str).eq(mode)]
        if m.empty:
            continue
        idx = pd.to_numeric(m["z_score"], errors="coerce").abs().argmax()
        row = m.iloc[int(idx)]
        for col in [
            "z_score",
            "beta",
            "wald_p",
            "p_value_calibrated",
            "fdr",
            "calibration_bin",
        ]:
            out[prefix + col] = row[col] if col in row.index else np.nan
            if mode in alias_prefix:
                out[alias_prefix[mode] + col] = out[prefix + col]
    return out


def _mode_prefix(mode: str) -> str:
    """Return a stable prefix for mode-specific output columns."""

    aliases = {
        "presence_absence": "presence",
        "copy_number": "copynumber",
    }
    mode = str(mode)
    if mode in aliases:
        return aliases[mode]
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", mode.strip().lower()).strip("_")
    return prefix or "mode"


def _empty_clade_stats(prefix: str) -> dict[str, object]:
    return {
        prefix + "n": 0,
        prefix + "n_trait": 0,
        prefix + "n_control": 0,
        prefix + "presence_fisher_p": math.nan,
        prefix + "presence_odds": math.nan,
        prefix + "copy_mw_p": math.nan,
        prefix + "fixed_present": False,
        prefix + "flat_absent": False,
        prefix + "segregating": False,
    }


def _clade_species_index(
    counts: pd.Series, trait: pd.Series, meta: pd.DataFrame, clade_col: str, clade: str
):
    idx = counts.index.intersection(trait.index).intersection(meta.index)
    return idx[meta.loc[idx, clade_col].astype(str).str.strip().eq(clade)]


def _presence_fisher(n_trait: int, n_ctrl: int, p_trait: int, p_ctrl: int):
    if not (n_trait and n_ctrl):
        return math.nan, math.nan
    table = [[p_trait, n_trait - p_trait], [p_ctrl, n_ctrl - p_ctrl]]
    return stats.fisher_exact(table, alternative="greater")


def _copy_mw_p(c: pd.Series, trait_mask: pd.Series, ctrl_mask: pd.Series) -> float:
    if not (trait_mask.sum() and ctrl_mask.sum()):
        return math.nan
    return float(mannwhitneyu_greater(c.loc[trait_mask], c.loc[ctrl_mask])["p"])


def _clade_stats(
    counts: pd.Series,
    trait: pd.Series,
    meta: pd.DataFrame,
    clade_col: str,
    clade: str,
) -> dict[str, object]:
    prefix = f"{clade.lower()}_"
    idx = _clade_species_index(counts, trait, meta, clade_col, clade)
    if len(idx) == 0:
        return _empty_clade_stats(prefix)

    c = counts.loc[idx].astype(float)
    y = trait.loc[idx].astype(int)
    pres = c.gt(0)
    trait_mask = y.eq(1)
    ctrl_mask = y.eq(0)
    n_trait = int(trait_mask.sum())
    n_ctrl = int(ctrl_mask.sum())
    p_trait = int((pres & trait_mask).sum())
    p_ctrl = int((pres & ctrl_mask).sum())
    prop_trait = _safe_ratio(p_trait, n_trait)
    prop_ctrl = _safe_ratio(p_ctrl, n_ctrl)
    mean_trait = float(c.loc[trait_mask].mean()) if n_trait else math.nan
    mean_ctrl = float(c.loc[ctrl_mask].mean()) if n_ctrl else math.nan
    odds, fisher_p = _presence_fisher(n_trait, n_ctrl, p_trait, p_ctrl)
    mw_p = _copy_mw_p(c, trait_mask, ctrl_mask)
    copy_fold = _safe_ratio(mean_trait, mean_ctrl)
    return {
        prefix + "n": int(len(idx)),
        prefix + "n_trait": n_trait,
        prefix + "n_control": n_ctrl,
        prefix + "present_trait": p_trait,
        prefix + "present_control": p_ctrl,
        prefix + "prop_trait": prop_trait,
        prefix + "prop_control": prop_ctrl,
        prefix + "presence_fold": _safe_ratio(prop_trait, prop_ctrl),
        prefix + "presence_fisher_p": fisher_p,
        prefix + "presence_odds": odds,
        prefix + "mean_copy_trait": mean_trait,
        prefix + "mean_copy_control": mean_ctrl,
        prefix + "copy_fold": copy_fold,
        prefix + "copy_mw_p": mw_p,
        prefix + "fixed_present": bool(n_trait > 0 and p_trait == n_trait),
        prefix + "flat_absent": bool(n_trait > 0 and p_trait == 0),
        prefix + "segregating": bool(p_trait > 0 and p_trait < n_trait),
    }


def _assign_fdr(rows: list[dict[str, object]], clades: Iterable[str]) -> None:
    for test in ["presence_fisher_p", "copy_mw_p"]:
        pvals: list[float] = []
        keys: list[tuple[dict[str, object], str]] = []
        for row in rows:
            for clade in clades:
                key = f"{clade.lower()}_{test}"
                pvals.append(float(row.get(key, math.nan)))
                keys.append((row, key.removesuffix("_p") + "_q"))
        qvals = bh_fdr(pvals)
        for (row, qkey), q in zip(keys, qvals):
            row[qkey] = q


def _node_significant_mask(matches: pd.DataFrame, alpha: float) -> pd.Series:
    if matches.empty:
        return pd.Series(dtype=bool)
    fdr_cols = [
        col
        for col in matches.columns
        if col in NODE_FDR_COLUMNS
        or col.lower().endswith("_fdr")
        or col.lower().endswith("_q")
    ]
    if not fdr_cols:
        return pd.Series(False, index=matches.index)
    fdr = matches[fdr_cols].apply(pd.to_numeric, errors="coerce")
    return fdr.le(float(alpha)).any(axis=1).fillna(False)


def _node_label_summary(matches: pd.DataFrame, significant: pd.Series) -> str:
    if matches.empty:
        return ""
    subset = matches.loc[significant.reindex(matches.index, fill_value=False)]
    if subset.empty:
        return ""
    for col in ["node_label", "node_id"]:
        if col in subset.columns:
            return ";".join(subset[col].astype(str).tolist())
    return ";".join(subset.index.astype(str).tolist())


def _clade_signal(
    row: pd.Series, clade: str, alpha: float, fixed_threshold: float
) -> dict[str, object]:
    prefix = f"{clade.lower()}_"
    prop_trait = float(row.get(prefix + "prop_trait", math.nan))
    prop_ctrl = float(row.get(prefix + "prop_control", math.nan))
    presence_fold = float(row.get(prefix + "presence_fold", math.nan))
    copy_fold = float(row.get(prefix + "copy_fold", math.nan))
    pq = float(row.get(prefix + "presence_fisher_q", math.nan))
    cq = float(row.get(prefix + "copy_mw_q", math.nan))
    n_trait = int(row.get(prefix + "n_trait", 0) or 0)
    n_ctrl = int(row.get(prefix + "n_control", 0) or 0)

    significant = _any_significant([pq, cq], alpha)
    fixed = n_trait > 0 and prop_trait >= fixed_threshold
    enriched = _is_enriched_signal(
        significant=significant,
        n_trait=n_trait,
        n_ctrl=n_ctrl,
        prop_trait=prop_trait,
        prop_ctrl=prop_ctrl,
        presence_fold=presence_fold,
        copy_fold=copy_fold,
    )
    present = n_trait > 0 and prop_trait >= 0.5
    segregating = bool(row.get(prefix + "segregating", False))
    return {
        "significant": significant,
        "fixed": fixed,
        "enriched": enriched,
        "present": present,
        "segregating": segregating,
    }


def _any_significant(qvals: list[float], alpha: float) -> bool:
    return any(np.isfinite(q) and q <= alpha for q in qvals)


def _is_fold_enriched(
    prop_trait: float, prop_ctrl: float, presence_fold: float, copy_fold: float
) -> bool:
    presence_enriched = (
        prop_trait > prop_ctrl and np.isfinite(presence_fold) and presence_fold >= 1.5
    )
    copy_enriched = np.isfinite(copy_fold) and copy_fold >= 1.5
    return bool(presence_enriched or copy_enriched)


def _is_enriched_signal(
    *,
    significant: bool,
    n_trait: int,
    n_ctrl: int,
    prop_trait: float,
    prop_ctrl: float,
    presence_fold: float,
    copy_fold: float,
) -> bool:
    return bool(
        significant
        and n_trait > 0
        and n_ctrl > 0
        and _is_fold_enriched(prop_trait, prop_ctrl, presence_fold, copy_fold)
    )


def _classify(
    row: pd.Series | dict[str, object],
    clades: Iterable[str],
    alpha: float,
    fixed_threshold: float,
) -> tuple[str, str]:
    if isinstance(row, dict):
        row = pd.Series(row)
    signals = {
        clade: _clade_signal(row, clade, alpha, fixed_threshold) for clade in clades
    }
    sig = _signal_clades(signals, "enriched")
    fixed = _signal_clades(signals, "fixed")
    present = _signal_clades(signals, "present")
    node_count_num = _node_count_number(row.get("node_significant_count", math.nan))

    if node_count_num is not None and node_count_num >= 2:
        labels = row.get("node_labels", "")
        return (
            "UNIVERSAL",
            f"significant in multiple dated nodes; node_count={node_count_num}; nodes={labels}",
        )
    if len(sig) >= 2:
        if node_count_num is None:
            return (
                "UNIVERSAL_BREADTH_CANDIDATE",
                "significant in " + ",".join(sig) + "; node tests not supplied",
            )
        return (
            "UNIVERSAL",
            "significant in " + ",".join(sig) + f"; node_count={node_count_num}",
        )
    if fixed and sig:
        return "HYBRID", "fixed/high in " + ",".join(
            fixed
        ) + "; segregating signal in " + ",".join(sig)
    if len(fixed) > 1:
        return (
            "BROAD_FIXED_MARKER",
            "fixed/high in " + ",".join(fixed) + " without within-clade contrast",
        )
    if len(sig) == 1:
        primary = sig[0]
        if len(present) <= 1:
            return f"CLADE_SPECIFIC_{primary}", f"single-clade signal in {primary}"
        return (
            f"CLADE_BIASED_{primary}",
            f"primary signal in {primary}; present in " + ",".join(present),
        )
    if len(fixed) == 1:
        return (
            f"CLADE_MARKER_{fixed[0]}",
            f"fixed/high in {fixed[0]} without within-clade contrast",
        )
    return "UNCLASSIFIED", "no within-clade enrichment under current thresholds"


def _signal_clades(signals: dict[str, dict[str, object]], field: str) -> list[str]:
    return [clade for clade, signal in signals.items() if signal[field]]


def _node_count_number(node_count: object) -> int | None:
    try:
        return int(node_count) if np.isfinite(float(node_count)) else None
    except (TypeError, ValueError):
        return None


def _load_trait_and_meta(
    phenotype_file: Path,
    phenotype_column: str,
    species_column: str,
    clade_column: str,
    prep_npz: Path | None,
) -> tuple[pd.Series, pd.DataFrame, list[str] | None]:
    pheno = pd.read_csv(phenotype_file, sep="\t")
    pheno.columns = pheno.columns.str.strip()
    for col in [species_column, clade_column]:
        if col not in pheno.columns:
            raise ValueError(f"phenotype file missing {col!r}")
    pheno[species_column] = _clean_species(pheno[species_column])
    pheno = pheno.set_index(species_column)

    species_subset = None
    if prep_npz is not None:
        prep = load_prep_bundle(prep_npz)
        species_subset = _clean_species(prep["species_list"])
        trait = pd.Series(
            prep["phenotype"].astype(float), index=species_subset, name=phenotype_column
        )
    else:
        if phenotype_column not in pheno.columns:
            raise ValueError(f"phenotype file missing {phenotype_column!r}")
        trait = pd.to_numeric(pheno[phenotype_column], errors="coerce")

    trait = trait.loc[trait.notna()].astype(int)
    meta = pheno.rename(columns={clade_column: "Family"})
    return trait, meta, species_subset


def _resolve_count_species(
    count_matrix: Path | None,
    trait: pd.Series,
    species_subset: list[str] | None = None,
    *,
    matrix_cache: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Return count-matrix header and species usable for this analysis."""

    if matrix_cache is not None:
        import json

        manifest = json.loads((Path(matrix_cache) / "manifest.json").read_text())
        header = ["feature_id", *[str(x) for x in manifest.get("species", [])]]
    elif count_matrix is not None:
        header = pd.read_csv(count_matrix, sep="\t", nrows=0).columns.tolist()
    else:
        raise ValueError("count_matrix or matrix_cache is required")
    trait_species = set(trait.index)
    species = [s for s in header[1:] if s in trait_species]
    if species_subset is not None:
        species_set = set(species_subset)
        species = [s for s in species if s in species_set]
    if not species:
        raise ValueError(
            "no overlapping count-matrix species and phenotype/prep species"
        )
    return header, species


def _load_count_subset(
    count_matrix: Path | None,
    ogs: list[str],
    header: list[str],
    species: list[str],
    *,
    matrix_cache: Path | None = None,
    matrix_read_batch_size: int = 20000,
) -> pd.DataFrame:
    """Load only selected OG rows and selected species columns."""

    store = MatrixStore(
        matrix_path=count_matrix,
        cache_path=matrix_cache,
        species_list=species,
        sep="\t",
        chunksize=matrix_read_batch_size,
        default_feature_type="orthogroup",
    )
    rows = store.get_rows(ogs)
    records = [
        {"orthogroup_id": og, **dict(zip(species, rows[og].counts))}
        for og in ogs
        if og in rows
    ]
    if not records:
        return pd.DataFrame(columns=species).rename_axis(header[0])
    return pd.DataFrame(records).set_index("orthogroup_id")


def _load_node_summary(node_summary: Path | None) -> pd.DataFrame:
    """Load optional internal-node summary and validate its join key."""

    if node_summary is None or not Path(node_summary).exists():
        return pd.DataFrame()
    node_df = pd.read_csv(node_summary)
    if "orthogroup_id" not in node_df.columns:
        raise ValueError("node summary must include orthogroup_id")
    return node_df


def _global_count_summary(
    counts: pd.Series, trait_aligned: pd.Series
) -> dict[str, object]:
    """Summarize global presence and copy-number contrasts."""

    trait_mask = trait_aligned.eq(1)
    ctrl_mask = trait_aligned.eq(0)
    counts = counts.loc[trait_aligned.index]
    pres = counts.gt(0)
    return {
        "global_present_species": int(pres.sum()),
        "global_mean_copy_trait": (
            float(counts.loc[trait_mask.index[trait_mask]].mean())
            if trait_mask.any()
            else math.nan
        ),
        "global_mean_copy_control": (
            float(counts.loc[ctrl_mask.index[ctrl_mask]].mean())
            if ctrl_mask.any()
            else math.nan
        ),
        "global_prop_trait": _safe_ratio(
            int((pres & trait_mask).sum()), int(trait_mask.sum())
        ),
        "global_prop_control": _safe_ratio(
            int((pres & ctrl_mask).sum()), int(ctrl_mask.sum())
        ),
    }


def _node_summary_for_og(
    node_df: pd.DataFrame, og: str, node_alpha: float
) -> dict[str, object]:
    """Return significant-node count and labels for one OG."""

    if node_df.empty:
        return {"node_significant_count": np.nan, "node_labels": np.nan}
    matches = node_df.loc[node_df["orthogroup_id"].astype(str).eq(str(og))]
    significant = _node_significant_mask(matches, node_alpha)
    return {
        "node_significant_count": int(significant.sum()),
        "node_labels": _node_label_summary(matches, significant),
    }


def _build_toolkit_rows(
    *,
    ogs: list[str],
    counts_df: pd.DataFrame,
    species: list[str],
    trait: pd.Series,
    meta: pd.DataFrame,
    stats_df: pd.DataFrame,
    clades: Iterable[str],
    node_df: pd.DataFrame,
    node_alpha: float,
) -> list[dict[str, object]]:
    """Build unclassified toolkit summary rows for selected OGs."""

    rows: list[dict[str, object]] = []
    for og in ogs:
        if og not in counts_df.index:
            continue
        counts = pd.to_numeric(counts_df.loc[og, species], errors="coerce")
        trait_aligned = trait.loc[trait.index.intersection(species)]
        row: dict[str, object] = {"orthogroup_id": og}
        row.update(_global_stats(stats_df, og))
        row.update(_global_count_summary(counts, trait_aligned))
        row["global_presence_fold"] = _safe_ratio(
            row["global_prop_trait"], row["global_prop_control"]
        )
        for clade in clades:
            row.update(_clade_stats(counts, trait_aligned, meta, "Family", clade))
        row.update(_node_summary_for_og(node_df, og, node_alpha))
        rows.append(row)
    return rows


def classify_toolkits(
    calibrated_stats: Path,
    count_matrix: Path,
    phenotype_file: Path,
    out_csv: Path,
    phenotype_column: str = "Eusocial_binary",
    species_column: str = "Species",
    clade_column: str = "Family",
    clades: Iterable[str] = DEFAULT_CLADES,
    top_n: int = 200,
    fdr_threshold: float | None = 0.05,
    alpha: float = 0.05,
    fixed_threshold: float = 0.9,
    node_summary: Path | None = None,
    node_alpha: float = 0.05,
    out_plot: Path | None = None,
    prep_npz: Path | None = None,
    matrix_cache: Path | None = None,
    matrix_read_batch_size: int = 20000,
) -> pd.DataFrame:
    stats_df = pd.read_csv(calibrated_stats)
    ogs = _top_ogs(stats_df, top_n=top_n, fdr_threshold=fdr_threshold)

    trait, meta, species_subset = _load_trait_and_meta(
        phenotype_file=phenotype_file,
        phenotype_column=phenotype_column,
        species_column=species_column,
        clade_column=clade_column,
        prep_npz=prep_npz,
    )

    header, species = _resolve_count_species(
        count_matrix, trait, species_subset, matrix_cache=matrix_cache
    )
    counts_df = _load_count_subset(
        count_matrix,
        ogs,
        header,
        species,
        matrix_cache=matrix_cache,
        matrix_read_batch_size=matrix_read_batch_size,
    )
    node_df = _load_node_summary(node_summary)
    rows = _build_toolkit_rows(
        ogs=ogs,
        counts_df=counts_df,
        species=species,
        trait=trait,
        meta=meta,
        stats_df=stats_df,
        clades=clades,
        node_df=node_df,
        node_alpha=node_alpha,
    )

    _assign_fdr(rows, clades)
    for row in rows:
        tag, reason = _classify(
            row, clades=clades, alpha=alpha, fixed_threshold=fixed_threshold
        )
        row["toolkit_tag"] = tag
        row["classification_reason"] = reason

    out = pd.DataFrame(rows)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    if out_plot is not None and len(out):
        import matplotlib.pyplot as plt

        top = out["toolkit_tag"].value_counts().sort_index()
        plt.figure(figsize=(10, 4))
        top.plot(kind="bar")
        plt.ylabel("Orthogroups")
        plt.title(f"Toolkit classification top {min(top_n, len(out))}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(out_plot, dpi=200)
        plt.close()
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibrated-stats", type=Path, required=True)
    p.add_argument("--count-matrix", type=Path, required=True)
    p.add_argument("--matrix-cache", type=Path)
    p.add_argument("--matrix-read-batch-size", type=int, default=20000)
    p.add_argument(
        "--matrix-cache-layout", choices=["dense", "sparse"], default="dense"
    )
    p.add_argument("--phenotype-file", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--phenotype-column", default="Eusocial_binary")
    p.add_argument("--species-column", default="Species")
    p.add_argument("--clade-column", default="Family")
    p.add_argument("--clades", default=",".join(DEFAULT_CLADES))
    p.add_argument("--top-n", type=int, default=200)
    p.add_argument("--fdr-threshold", type=float, default=0.05)
    p.add_argument("--within-clade-alpha", type=float, default=0.05)
    p.add_argument("--fixed-threshold", type=float, default=0.9)
    p.add_argument("--node-summary", type=Path)
    p.add_argument("--node-alpha", type=float, default=0.05)
    p.add_argument("--out-plot", type=Path)
    p.add_argument("--prep-npz", type=Path)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    clades = tuple(args.clades.split(","))
    out = classify_toolkits(
        calibrated_stats=args.calibrated_stats,
        count_matrix=args.count_matrix,
        phenotype_file=args.phenotype_file,
        out_csv=args.out_csv,
        phenotype_column=args.phenotype_column,
        species_column=args.species_column,
        clade_column=args.clade_column,
        clades=clades,
        top_n=args.top_n,
        fdr_threshold=args.fdr_threshold,
        alpha=args.within_clade_alpha,
        fixed_threshold=args.fixed_threshold,
        node_summary=args.node_summary,
        node_alpha=args.node_alpha,
        out_plot=args.out_plot,
        prep_npz=args.prep_npz,
        matrix_cache=args.matrix_cache,
        matrix_read_batch_size=args.matrix_read_batch_size,
    )
    print(f"Wrote {len(out)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
