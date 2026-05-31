"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from orthoglmm.statistics import mid_p_upper_array, uniform_ks, valid_p_mask


# ------------------------------ evaluate-null ------------------------------


def _summarize_uniform_pvalues(
    name: str, arr: np.ndarray, bins: int, alpha: float
) -> dict:
    from scipy.stats import chisquare  # local import to keep base deps minimal

    x = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    x = x[valid_p_mask(x)]
    if x.size == 0:
        return {
            "name": name,
            "n": 0,
            "ks_D": np.nan,
            "ks_p": np.nan,
            "chi2": np.nan,
            "chi2_p": np.nan,
            "frac_le_0.01": np.nan,
            "frac_le_0.05": np.nan,
            "frac_le_0.10": np.nan,
            "q10": np.nan,
            "q50": np.nan,
            "q90": np.nan,
        }
    ks = uniform_ks(x)
    counts, _ = np.histogram(x, bins=np.linspace(0.0, 1.0, bins + 1))
    exp = np.full(bins, x.size / bins)
    chi2, chi2_p = chisquare(counts, f_exp=exp)
    return {
        "name": name,
        "n": int(x.size),
        "ks_D": float(ks["ks_d"]),
        "ks_p": float(ks["ks_p"]),
        "chi2": float(chi2),
        "chi2_p": float(chi2_p),
        "frac_le_0.01": float((x <= 0.01).mean()),
        "frac_le_0.05": float((x <= 0.05).mean()),
        "frac_le_0.10": float((x <= 0.10).mean()),
        "q10": float(np.quantile(x, 0.10)),
        "q50": float(np.quantile(x, 0.50)),
        "q90": float(np.quantile(x, 0.90)),
    }


def _evaluate_null_columns(df: pd.DataFrame, requested: Iterable[str]) -> list[str]:
    """Return requested p-value columns plus legacy isotonic columns if present."""

    cols = list(requested)
    for col in ("presence_iso", "copynumber_iso"):
        if col in df.columns and col not in cols:
            cols.append(col)
    return cols


def _format_uniform_summary(res: dict) -> str:
    return (
        f"- {res['name']}: n={res['n']}, KS D={res['ks_D']:.3f}, p={res['ks_p']:.3g}; "
        f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.3g}; "
        f"≤0.01={res['frac_le_0.01']:.3f}, ≤0.05={res['frac_le_0.05']:.3f}, ≤0.10={res['frac_le_0.10']:.3f}; "
        f"q10/50/90={res['q10']:.3f}/{res['q50']:.3f}/{res['q90']:.3f}"
    )


def _summarize_bayes_column(name: str, values: np.ndarray) -> dict[str, object]:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return {
        "name": name,
        "n": int(x.size),
        "frac_le_0.05": float((x <= 0.05).mean()) if x.size else float("nan"),
    }


def cmd_evaluate_null(args: argparse.Namespace) -> None:
    summary_path = Path(args.summary)
    if summary_path.is_dir():
        summary_path = summary_path / "null_suite_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)

    print("Calibration summary (Uniform(0,1) checks):")
    for col in _evaluate_null_columns(df, args.columns):
        if col not in df.columns:
            print(f"- {col}: [missing column]")
            continue
        res = _summarize_uniform_pvalues(
            col, df[col].dropna().to_numpy(), bins=args.bins, alpha=args.alpha
        )
        print(_format_uniform_summary(res))

    for bayes_col in ("presence_bayes", "copynumber_bayes"):
        if bayes_col in df.columns:
            res = _summarize_bayes_column(bayes_col, df[bayes_col].dropna().to_numpy())
            print(
                f"- {res['name']}: n={res['n']}, frac ≤0.05 = {res['frac_le_0.05']:.3f}"
            )


def cmd_build_calibrator(args: argparse.Namespace) -> None:
    from orthoglmm.nulls import build_calibrator_from_null_dirs

    out = build_calibrator_from_null_dirs([Path(args.null_dir)])
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote calibrator to {args.out}")
    for k in ("presence", "copynumber"):
        if out.get(k):
            print(
                f"  {k}: {out['n_points'][k]} points, {len(out[k]['z'])} steps; p@z=[{out[k]['p'][0]:.3f} @ {out[k]['z'][0]:.2f} ... {out[k]['p'][-1]:.3e} @ {out[k]['z'][-1]:.2f}]"
            )
        else:
            print(f"  {k}: no data")


def _extract_node_canary_zbeta(path: Path) -> list[float]:
    """Extract finite node-canary z_beta values from one result JSON."""
    try:
        obj = json.loads(path.read_text())
    except Exception as exc:
        warnings.warn(f"{path}: failed to read JSON: {exc}", UserWarning)
        return []

    node_canary = obj.get("node_canary_null") or {}
    values = node_canary.get("zbeta")
    if values is None:
        warnings.warn(f"{path}: missing node_canary_null.zbeta", UserWarning)
        return []
    if not isinstance(values, (list, tuple)):
        warnings.warn(f"{path}: node_canary_null.zbeta is not a list", UserWarning)
        return []
    if not values:
        warnings.warn(f"{path}: empty node_canary_null.zbeta", UserWarning)
        return []

    out: list[float] = []
    for idx, value in enumerate(values):
        try:
            z = float(value)
        except (TypeError, ValueError):
            warnings.warn(
                f"{path}: non-numeric node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
            continue
        if np.isfinite(z):
            out.append(z)
        else:
            warnings.warn(
                f"{path}: non-finite node_canary_null.zbeta[{idx}]={value!r}",
                UserWarning,
            )
    return out


def _build_node_calibrator_payload(
    json_glob: str,
    *,
    created: str | None = None,
) -> dict[str, object]:
    """Build an isotonic node-calibrator payload from result JSON files."""
    from orthoglmm.nulls import isotonic_decreasing_fit

    import glob

    zs: list[float] = []
    for path in sorted(glob.glob(json_glob)):
        zs.extend(_extract_node_canary_zbeta(Path(path)))
    if not zs:
        raise SystemExit(
            "No finite zbeta values found in node_canary_null across JSONs."
        )

    z_arr = np.asarray(zs, dtype=float)
    zs_sorted = np.sort(z_arr)
    pvals = mid_p_upper_array(zs_sorted, z_arr)
    zb, pb = isotonic_decreasing_fit(zs_sorted, pvals)
    if created is None:
        created = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    return {
        "stat": "z_beta",
        "tail": "upper",
        "source": json_glob,
        "created": created,
        "node": {"z": list(map(float, zb)), "p": list(map(float, pb))},
        "n_points": int(z_arr.size),
    }


def cmd_build_node_calibrator(args: argparse.Namespace) -> None:
    out = _build_node_calibrator_payload(args.json_glob)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        f"Wrote node calibrator to {args.out} "
        f"(n={out['n_points']}, steps={len(out['node']['z'])})"
    )


# ------------------------------- summarize-og -------------------------------


def cmd_summarize_og(args: argparse.Namespace) -> None:
    try:
        import summarize_result as _sr
    except Exception as e:
        raise SystemExit(f"Could not import summarize_result.py from repo root: {e}")
    try:
        obj = json.loads(Path(args.json_file).read_text())
    except Exception as e:
        raise SystemExit(f"Failed to read JSON: {e}")
    txt = _sr.summarize(
        obj,
        alpha=args.alpha,
        emp_alpha=args.emp_alpha,
        markdown=args.markdown,
        metrics_csv=args.metrics_csv,
    )
    print(txt)


# ---------------------------- tree-sweep-summary ---------------------------


def _resolve_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _load_sweep_table(
    path: Path,
    *,
    id_col: str,
    test_col: str | None,
    test_value: str | None,
    z_col: str | None,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise SystemExit(f"{path}: missing id column '{id_col}'")
    if test_col and test_value:
        if test_col not in df.columns:
            raise SystemExit(f"{path}: missing test column '{test_col}'")
        df = df[df[test_col].astype(str) == str(test_value)].copy()
    z_pick = z_col or _resolve_col(df, ["z_beta", "z_score", "z", "stat_z_beta"])
    if not z_pick:
        raise SystemExit(f"{path}: could not find a z column; pass --z-col")
    out = df[[id_col, z_pick]].copy()
    out.columns = [id_col, "z"]
    out["z"] = pd.to_numeric(out["z"], errors="coerce")
    out = out.dropna(subset=["z"])
    return out


def _top_k_overlap(a: pd.Series, b: pd.Series, k: int) -> float:
    if k <= 0:
        return float("nan")
    top_a = set(a.abs().nlargest(k).index)
    top_b = set(b.abs().nlargest(k).index)
    if not top_a or not top_b:
        return float("nan")
    denom = float(min(k, len(top_a), len(top_b)))
    if denom <= 0:
        return float("nan")
    return len(top_a & top_b) / denom


def cmd_tree_sweep_summary(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.stats]
    if len(paths) < 2:
        raise SystemExit("Provide at least two stats CSVs to compare.")
    labels = args.labels or [p.stem for p in paths]
    if len(labels) != len(paths):
        raise SystemExit("labels length must match stats files.")

    test_col = args.test_col
    if not test_col:
        sample_df = pd.read_csv(paths[0], nrows=5)
        test_col = _resolve_col(sample_df, ["test_mode", "test"])

    tables = []
    for p in paths:
        tbl = _load_sweep_table(
            p,
            id_col=args.id_col,
            test_col=test_col,
            test_value=args.test,
            z_col=args.z_col,
        )
        tables.append(tbl)

    ref = tables[0].set_index(args.id_col)
    rows = []
    for label, tbl in zip(labels[1:], tables[1:]):
        cur = tbl.set_index(args.id_col)
        merged = ref.join(cur, how="inner", lsuffix="_ref", rsuffix="_cur")
        merged = merged.dropna()
        n_shared = int(merged.shape[0])
        if n_shared == 0:
            rows.append(
                {
                    "ref": labels[0],
                    "other": label,
                    "n_shared": 0,
                    "pearson_z": float("nan"),
                    "spearman_z": float("nan"),
                    "sign_concordance": float("nan"),
                    "topk_overlap": float("nan"),
                }
            )
            continue
        z_ref = merged["z_ref"]
        z_cur = merged["z_cur"]
        pearson = float(z_ref.corr(z_cur, method="pearson"))
        spearman = float(z_ref.corr(z_cur, method="spearman"))
        sign_conc = float((np.sign(z_ref) == np.sign(z_cur)).mean())
        topk = _top_k_overlap(z_ref, z_cur, args.top_k)
        rows.append(
            {
                "ref": labels[0],
                "other": label,
                "n_shared": n_shared,
                "pearson_z": pearson,
                "spearman_z": spearman,
                "sign_concordance": sign_conc,
                "topk_overlap": topk,
            }
        )

    out_df = pd.DataFrame(rows)
    if args.out:
        Path(args.out).write_text(out_df.to_csv(index=False))
        print(f"Wrote sweep summary to {args.out}")
    else:
        print(out_df.to_string(index=False))


# ------------------------------- prep-tree -------------------------------


def _read_species_list(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        s = ln.strip()
        if s:
            out.append(s)
    return out


def _parse_cols(value: str | None) -> tuple[str, str] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 2:
        raise SystemExit(f"Expected two comma-separated columns, got: {value}")
    return parts[0], parts[1]


def _load_mapping(
    path: Path,
    *,
    cols: tuple[str, str] | None,
    casefold: bool,
    left_candidates: Iterable[str],
    right_candidates: Iterable[str],
) -> tuple[dict[str, str], tuple[str, str]]:
    df = pd.read_csv(path, sep=None, engine="python")
    if df.shape[1] < 2:
        raise SystemExit(f"{path}: mapping file must have at least two columns")
    if cols is None:
        left = _resolve_col(df, left_candidates)
        right = _resolve_col(df, right_candidates)
        if left is None or right is None:
            left = df.columns[0]
            right = df.columns[1]
    else:
        left, right = cols
        if left not in df.columns or right not in df.columns:
            raise SystemExit(f"{path}: missing mapping columns {left}, {right}")

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        src = str(row[left]).strip()
        dst = str(row[right]).strip()
        if not src or not dst:
            continue
        key = src.casefold() if casefold else src
        if key in mapping and mapping[key] != dst:
            raise SystemExit(
                f"{path}: conflicting mapping for '{src}' -> '{mapping[key]}' vs '{dst}'"
            )
        mapping[key] = dst
    return mapping, (left, right)


def _load_genus_map(
    path: Path,
    *,
    cols: tuple[str, str] | None,
    casefold: bool,
) -> tuple[dict[str, str], tuple[str, str]]:
    return _load_mapping(
        path,
        cols=cols,
        casefold=casefold,
        left_candidates=("species", "taxon", "name"),
        right_candidates=("genus",),
    )


def _apply_name_map(
    name: str, mapping: dict[str, str] | None, *, casefold: bool
) -> str:
    if not mapping:
        return name
    key = name.casefold() if casefold else name
    return mapping.get(key, name)


def _infer_genus(
    name: str, genus_map: dict[str, str] | None, seps: list[str], casefold: bool
) -> str:
    mapped = _apply_name_map(name, genus_map, casefold=casefold)
    if mapped != name:
        return mapped
    for sep in seps:
        if sep and sep in name:
            return name.split(sep)[0]
    parts = name.split()
    return parts[0] if parts else ""


def _tree_leaf_labels(tree) -> list[str]:
    return [
        leaf.taxon.label for leaf in tree.leaf_node_iter() if leaf.taxon is not None
    ]


def _ensure_unique_tree_labels(labels: list[str], message: str) -> None:
    if len(labels) != len(set(labels)):
        raise SystemExit(message)


def cmd_prep_tree(args: argparse.Namespace) -> None:
    import dendropy

    species_input = _read_species_list(Path(args.species_list))
    if not species_input:
        raise SystemExit("Species list is empty.")

    alias_map: dict[str, str] = {}
    alias_cols_used: tuple[str, str] | None = None
    if args.alias_map:
        alias_map, alias_cols_used = _load_mapping(
            Path(args.alias_map),
            cols=_parse_cols(args.alias_cols),
            casefold=args.alias_casefold,
            left_candidates=("alias", "from", "old", "source", "input"),
            right_candidates=("canonical", "to", "new", "target", "output"),
        )

    species_canonical = [
        _apply_name_map(s, alias_map, casefold=args.alias_casefold)
        for s in species_input
    ]
    seen = set()
    dupes: list[str] = []
    for s in species_canonical:
        if s in seen:
            if s not in dupes:
                dupes.append(s)
        else:
            seen.add(s)
    if dupes:
        raise SystemExit(
            f"Species list contains duplicates after aliasing: {sorted(dupes)[:5]}"
        )

    tree = dendropy.Tree.get(
        path=str(args.tree), schema="newick", preserve_underscores=True
    )
    tree_tip_original: dict[str, str] = {}
    for leaf in tree.leaf_node_iter():
        if leaf.taxon is not None and leaf.taxon.label is not None:
            orig = str(leaf.taxon.label)
        else:
            orig = str(getattr(leaf, "label", "") or "")
        canon = _apply_name_map(orig, alias_map, casefold=args.alias_casefold)
        if leaf.taxon is not None:
            leaf.taxon.label = canon
        else:
            leaf.label = canon
        tree_tip_original[canon] = orig

    tree_labels = _tree_leaf_labels(tree)
    _ensure_unique_tree_labels(
        tree_labels,
        "Tree tips contain duplicates after aliasing; fix alias map or tree labels.",
    )

    target_set = set(species_canonical)
    tree_labels_before = set(tree_labels)

    pruned_labels: list[str] = []
    if args.prune_extras:
        to_prune = []
        for leaf in tree.leaf_node_iter():
            label = leaf.taxon.label if leaf.taxon is not None else None
            if label and label not in target_set:
                pruned_labels.append(label)
                if leaf.taxon is not None:
                    to_prune.append(leaf.taxon)
        if to_prune:
            tree.prune_taxa(to_prune)

    # Recompute labels after pruning
    tree_labels = _tree_leaf_labels(tree)
    tree_label_set = set(tree_labels)

    genus_map: dict[str, str] = {}
    if args.genus_map:
        genus_map, _ = _load_genus_map(
            Path(args.genus_map),
            cols=_parse_cols(args.genus_cols),
            casefold=args.genus_casefold,
        )

    genus_seps = [s for s in (args.genus_sep or "_").split(",") if s.strip()]
    if " " not in genus_seps:
        genus_seps.append(" ")

    missing = [s for s in species_canonical if s not in tree_label_set]
    grafted: dict[str, str] = {}
    dropped: dict[str, str] = {}

    if args.graft_missing and missing:
        genus_to_nodes: dict[str, list[dendropy.Node]] = {}
        for leaf in tree.leaf_node_iter():
            label = leaf.taxon.label if leaf.taxon is not None else None
            if not label:
                continue
            genus = _infer_genus(label, genus_map, genus_seps, args.genus_casefold)
            genus_to_nodes.setdefault(genus, []).append(leaf)
        for genus, nodes in genus_to_nodes.items():
            nodes.sort(key=lambda n: (n.taxon.label if n.taxon else ""))

        donor_idx: dict[str, int] = {}

        for sp in missing:
            genus = _infer_genus(sp, genus_map, genus_seps, args.genus_casefold)
            donors = genus_to_nodes.get(genus) or []
            if not donors:
                dropped[sp] = "no_genus_match"
                continue
            if args.donor_policy == "cycle":
                idx = donor_idx.get(genus, 0)
                donor = donors[idx % len(donors)]
                donor_idx[genus] = idx + 1
            else:
                donor = donors[0]
            parent = donor.parent_node
            branch_len = args.graft_branch_length
            if branch_len is None:
                branch_len = donor.edge_length if donor.edge_length is not None else 1.0
            taxon = tree.taxon_namespace.require_taxon(label=sp)
            new_node = dendropy.Node(taxon=taxon, edge_length=float(branch_len))
            if parent is None:
                new_root = dendropy.Node()
                tree.seed_node = new_root
                new_root.add_child(donor)
                new_root.add_child(new_node)
            else:
                parent.add_child(new_node)
            grafted[sp] = donor.taxon.label if donor.taxon else ""

    # Final labels
    final_labels = _tree_leaf_labels(tree)
    final_set = set(final_labels)

    if args.require_complete:
        missing_after = [s for s in species_canonical if s not in final_set]
        if missing_after:
            raise SystemExit(f"Missing species after graft/prune: {missing_after[:5]}")

    if args.species_order == "tree":
        species_out = final_labels
    else:
        species_out = [s for s in species_canonical if s in final_set]

    Path(args.out_species_list).write_text(
        "\n".join(species_out) + "\n", encoding="utf-8"
    )
    tree.write(path=str(args.out_tree), schema="newick", suppress_rooting=True)

    report_path = (
        Path(args.report)
        if args.report
        else Path(args.out_tree).with_suffix(".report.csv")
    )
    rows: list[dict] = []
    for orig, canon in zip(species_input, species_canonical):
        genus = _infer_genus(canon, genus_map, genus_seps, args.genus_casefold)
        if canon in grafted:
            action = "grafted"
            donor = grafted[canon]
        elif canon in final_set:
            action = "matched"
            donor = ""
        else:
            action = (
                "dropped_no_genus_match"
                if canon in dropped
                else "dropped_graft_disabled"
            )
            donor = ""
        rows.append(
            {
                "record_type": "species_list",
                "input_name": orig,
                "canonical_name": canon,
                "genus": genus,
                "in_tree_before": canon in tree_labels_before,
                "in_tree_after": canon in final_set,
                "action": action,
                "donor": donor,
            }
        )

    for label in pruned_labels:
        genus = _infer_genus(label, genus_map, genus_seps, args.genus_casefold)
        rows.append(
            {
                "record_type": "tree_tip",
                "input_name": tree_tip_original.get(label, label),
                "canonical_name": label,
                "genus": genus,
                "in_tree_before": True,
                "in_tree_after": False,
                "action": "pruned",
                "donor": "",
            }
        )

    if report_path.suffix.lower() == ".json":
        payload = {
            "species": [r for r in rows if r.get("record_type") == "species_list"],
            "pruned_tips": [r for r in rows if r.get("record_type") == "tree_tip"],
            "alias_map": {"path": args.alias_map, "cols": alias_cols_used},
            "genus_map": {"path": args.genus_map, "cols": _parse_cols(args.genus_cols)},
            "summary": {
                "n_species_input": len(species_input),
                "n_species_output": len(species_out),
                "n_pruned": len(pruned_labels),
                "n_grafted": len(grafted),
                "n_dropped": len(
                    [r for r in rows if r.get("action", "").startswith("dropped")]
                ),
            },
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        pd.DataFrame(rows).to_csv(report_path, index=False)

    print(f"Wrote tree: {args.out_tree}")
    print(f"Wrote species list: {args.out_species_list}")
    print(f"Wrote report: {report_path}")


# ---------------------------- tree-batch-rename ----------------------------


def _iter_tree_paths(tree_glob: str | None, tree_list: str | None) -> list[Path]:
    import glob

    if tree_list:
        lines = Path(tree_list).read_text(encoding="utf-8").splitlines()
        paths = [Path(ln.strip()) for ln in lines if ln.strip()]
    elif tree_glob:
        paths = [Path(p) for p in glob.glob(tree_glob)]
    else:
        raise SystemExit("Provide --tree-glob or --tree-list.")
    if not paths:
        raise SystemExit("No trees found.")
    return sorted(paths)


def cmd_tree_batch_rename(args: argparse.Namespace) -> None:
    import dendropy

    alias_map, alias_cols_used = _load_mapping(
        Path(args.alias_map),
        cols=_parse_cols(args.alias_cols),
        casefold=args.alias_casefold,
        left_candidates=("alias", "from", "old", "source", "input"),
        right_candidates=("canonical", "to", "new", "target", "output"),
    )

    keep_set = None
    if args.species_list:
        keep_set = set(_read_species_list(Path(args.species_list)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for tree_path in _iter_tree_paths(args.tree_glob, args.tree_list):
        tree = dendropy.Tree.get(
            path=str(tree_path), schema="newick", preserve_underscores=True
        )
        labels_before = _tree_leaf_labels(tree)
        renamed = 0
        for leaf in tree.leaf_node_iter():
            if leaf.taxon is None or leaf.taxon.label is None:
                continue
            orig = str(leaf.taxon.label)
            new = _apply_name_map(orig, alias_map, casefold=args.alias_casefold)
            if new != orig:
                renamed += 1
                leaf.taxon.label = new
        labels_after = _tree_leaf_labels(tree)
        _ensure_unique_tree_labels(
            labels_after, f"{tree_path}: duplicate tip labels after renaming"
        )

        pruned = 0
        if keep_set is not None:
            to_prune = []
            for leaf in tree.leaf_node_iter():
                if leaf.taxon is None:
                    continue
                if leaf.taxon.label not in keep_set:
                    to_prune.append(leaf.taxon)
            pruned = len(to_prune)
            if to_prune:
                tree.prune_taxa(to_prune)
        labels_final = _tree_leaf_labels(tree)

        suffix = args.suffix or ""
        out_name = tree_path.stem + suffix + tree_path.suffix
        out_path = out_dir / out_name
        if out_path.exists() and not args.overwrite:
            raise SystemExit(f"{out_path} exists; use --overwrite to replace.")
        tree.write(path=str(out_path), schema="newick", suppress_rooting=True)

        rows.append(
            {
                "tree": str(tree_path),
                "out_tree": str(out_path),
                "n_tips_before": len(labels_before),
                "n_tips_after": len(labels_final),
                "n_renamed": renamed,
                "n_pruned": pruned,
                "alias_map": str(args.alias_map),
                "alias_cols": ",".join(alias_cols_used),
            }
        )

    if args.report:
        report_path = Path(args.report)
        pd.DataFrame(rows).to_csv(report_path, index=False)
        print(f"Wrote report: {report_path}")


# ----------------------------- tree-sweep-run -----------------------------


def _iter_tree_inputs(args: argparse.Namespace) -> list[tuple[str, str]]:
    trees = []
    if args.tree_list:
        lines = Path(args.tree_list).read_text(encoding="utf-8").splitlines()
        trees = [ln.strip() for ln in lines if ln.strip()]
    else:
        trees = list(args.trees or [])
    if not trees:
        raise SystemExit("Provide --trees or --tree-list.")
    labels = args.labels or [Path(t).stem for t in trees]
    if len(labels) != len(trees):
        raise SystemExit("labels length must match trees.")
    return list(zip(trees, labels))


def _create_relatedness_matrix(
    tree_path: str, output_matrix: str, output_species: str
) -> None:
    try:
        from create_phylo_relatedness_matrix import create_relatedness_matrix
    except Exception as exc:
        raise SystemExit(f"Failed to import create_phylo_relatedness_matrix: {exc}")
    create_relatedness_matrix(tree_path, output_matrix, output_species)


def _load_script_module(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _validate_tree_sweep_run_args(args: argparse.Namespace) -> None:
    if args.run_calibrate and args.out_format == "parquet":
        raise SystemExit(
            "Calibration requires CSV output; use --out-format csv or both."
        )


def _tree_sweep_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "covariance": run_dir / "covariance_matrix.txt",
        "species": run_dir / "species_names.txt",
        "prep_prefix": run_dir / "prep",
        "stats": run_dir / "genome_wide_stats.csv",
        "meta": run_dir / "genome_wide_meta.json",
        "calibrated_prefix": run_dir / "calibrated",
    }


def _tree_sweep_prep_args(
    args: argparse.Namespace,
    *,
    species_path: Path,
    cov_path: Path,
    prep_prefix: Path,
) -> argparse.Namespace:
    return argparse.Namespace(
        species_list=str(species_path),
        cov_matrix=str(cov_path),
        phenotype_file=args.phenotype_file,
        phenotype_column=args.phenotype_column,
        covariate_columns=args.covariate_columns,
        busco_column=args.busco_column,
        keep_missing=args.keep_missing,
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        pc_k=args.pc_k,
        out_prefix=str(prep_prefix),
    )


def _tree_sweep_solver_args(
    args: argparse.Namespace,
    *,
    prep_prefix: Path,
    stats_csv: Path,
    meta_json: Path,
) -> argparse.Namespace:
    return argparse.Namespace(
        prep_npz=str(prep_prefix) + ".npz",
        gene_tree_glob=args.gene_tree_glob,
        gene_tree_list=args.gene_tree_list,
        count_matrix=args.count_matrix,
        count_matrix_sep=args.count_matrix_sep,
        ridge_lambda=args.ridge_lambda,
        neff_threshold=args.neff_threshold,
        rho_blend=args.rho_blend,
        pad_length=args.pad_length,
        out_csv=str(stats_csv),
        out_format=args.out_format,
        out_meta=str(meta_json),
    )


def _tree_sweep_calibration_args(
    args: argparse.Namespace,
    *,
    prep_prefix: Path,
    stats_csv: Path,
    tree_path: str,
    calibrated_prefix: Path,
) -> argparse.Namespace:
    return argparse.Namespace(
        genome_wide=str(stats_csv),
        prep_npz=str(prep_prefix) + ".npz",
        n_null=args.n_null,
        top_n=args.top_n,
        null_batch_size=args.null_batch_size,
        skip_null_parquet=args.skip_null_parquet,
        null_mode=args.null_mode,
        null_mix=args.null_mix,
        species_tree=tree_path,
        clade_blocks=args.clade_blocks,
        clade_noise=args.clade_noise,
        seed=args.seed,
        out_prefix=str(calibrated_prefix),
    )


def cmd_tree_sweep_run(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prep_mod = _load_script_module(
        "prepare_data", repo_root / "scripts" / "prepare_data.py"
    )
    ridge_mod = _load_script_module(
        "run_ridge_solver", repo_root / "scripts" / "run_ridge_solver.py"
    )
    calibrate_mod = _load_script_module(
        "calibrate", repo_root / "scripts" / "calibrate.py"
    )

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    _validate_tree_sweep_run_args(args)

    for tree_path, label in _iter_tree_inputs(args):
        run_dir = out_root / label
        if run_dir.exists() and not args.overwrite:
            raise SystemExit(f"{run_dir} exists; use --overwrite to reuse.")
        run_dir.mkdir(parents=True, exist_ok=True)

        paths = _tree_sweep_paths(run_dir)
        _create_relatedness_matrix(
            tree_path,
            str(paths["covariance"]),
            str(paths["species"]),
        )

        prep_args = _tree_sweep_prep_args(
            args,
            species_path=paths["species"],
            cov_path=paths["covariance"],
            prep_prefix=paths["prep_prefix"],
        )
        prep_mod.main(prep_args)

        solver_args = _tree_sweep_solver_args(
            args,
            prep_prefix=paths["prep_prefix"],
            stats_csv=paths["stats"],
            meta_json=paths["meta"],
        )
        ridge_mod.main(solver_args)

        if args.run_calibrate:
            cal_args = _tree_sweep_calibration_args(
                args,
                prep_prefix=paths["prep_prefix"],
                stats_csv=paths["stats"],
                tree_path=tree_path,
                calibrated_prefix=paths["calibrated_prefix"],
            )
            calibrate_mod.main(cal_args)

        print(f"[tree-sweep-run] finished {label}")


# ------------------------ trait-evolution-diagnostics -----------------------


def _trait_evolution_command(
    args: argparse.Namespace, *, rscript: str, script_path: Path
) -> list[str]:
    cmd = [
        rscript,
        str(script_path),
        "--tree",
        args.tree,
        "--phenotype-csv",
        args.phenotype_csv,
        "--species-column",
        args.species_column,
        "--trait-column",
        args.trait_column,
        "--out-csv",
        args.out_csv,
    ]
    if args.out_json:
        cmd.extend(["--out-json", args.out_json])
    return cmd


def cmd_trait_evolution(args: argparse.Namespace) -> None:
    import shutil
    import subprocess

    rscript = args.rscript or shutil.which("Rscript")
    if not rscript:
        raise SystemExit("Rscript not found in PATH; install R or pass --rscript.")

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "trait_evolution_diagnostics.R"
    if not script_path.exists():
        raise SystemExit(f"Missing script: {script_path}")

    cmd = _trait_evolution_command(args, rscript=rscript, script_path=script_path)
    subprocess.run(cmd, check=True)


# --------------------------- residualize-trait ------------------------------


def _log10_safe(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return np.log10(arr)


def _prepare_residualization_inputs(
    df: pd.DataFrame,
    *,
    trait_column: str,
    covariate_columns: list[str],
    log10_trait: bool,
    log10_covariates: bool,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols = [trait_column] + list(covariate_columns)
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Missing columns: {missing_cols}")

    sub = df[cols].copy()
    sub = sub.apply(pd.to_numeric, errors="coerce")
    mask = sub.notna().all(axis=1)
    sub = sub[mask]
    if sub.empty:
        raise SystemExit("No rows left after dropping missing values.")

    y = sub[trait_column].to_numpy(dtype=float)
    X = sub[list(covariate_columns)].to_numpy(dtype=float)

    if log10_trait:
        if np.any(y <= 0):
            raise SystemExit("Trait has non-positive values; cannot log10.")
        y = _log10_safe(y)
    if log10_covariates:
        if np.any(X <= 0):
            raise SystemExit("Covariates have non-positive values; cannot log10.")
        X = _log10_safe(X)
    return sub, y, X


def _residualize_vectors(y: np.ndarray, X: np.ndarray, method: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if method == "sma":
        if X.shape[1] != 1:
            raise SystemExit("SMA requires exactly one covariate.")
        x = X[:, 0]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        sx = float(np.std(x, ddof=1))
        sy = float(np.std(y, ddof=1))
        if sx == 0 or sy == 0:
            raise SystemExit("Cannot compute SMA with zero variance.")
        r = float(np.corrcoef(x, y)[0, 1])
        slope = float(np.sign(r) * (sy / sx))
        intercept = float(y_mean - slope * x_mean)
        y_hat = intercept + slope * x
    else:
        X_design = np.column_stack([np.ones(len(y)), X])
        coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        y_hat = X_design @ coef
    return y - y_hat


def cmd_residualize_trait(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input_csv)
    sub, y, X = _prepare_residualization_inputs(
        df,
        trait_column=args.trait_column,
        covariate_columns=list(args.covariate_columns),
        log10_trait=args.log10_trait,
        log10_covariates=args.log10_covariates,
    )
    resid = _residualize_vectors(y, X, args.method)
    out_col = args.out_column or f"{args.trait_column}_resid"
    df[out_col] = np.nan
    df.loc[sub.index, out_col] = resid
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote residualized trait to {args.out_csv} (column: {out_col})")


def _node_scan_config_from_args(args: argparse.Namespace):
    from orthoglmm.node_scan import NodeScanConfig

    return NodeScanConfig(
        min_clade_size=args.min_clade_size,
        min_out_size=args.min_out_size,
        min_total_positives=args.min_total_positives,
        node_prefilter_topk=args.node_prefilter_topk,
        node_prefilter_min_abs_score=args.node_prefilter_min_abs_score,
        node_screen_backend=args.node_screen_backend,
        node_screen_topk=args.node_screen_topk,
        node_screen_ridge_lambda=args.node_screen_ridge_lambda,
        node_screen_irls_steps=args.node_screen_irls_steps,
        node_screen_pad_nodes=args.node_screen_pad_nodes,
        node_prune_similarity=args.node_prune_similarity,
        node_null_perms=args.node_null_perms,
        clade_blocks=args.clade_blocks,
        ridge_lambda=args.ridge_lambda,
        focal_ridge_lambda=args.focal_ridge_lambda,
        neff_threshold=args.neff_threshold,
        rho_blend=args.rho_blend,
        pad_length=args.pad_length,
        seed=args.seed,
        run_stepwise=args.run_stepwise,
        stepwise_alpha=args.stepwise_alpha,
        max_origins=args.max_origins,
    )


def _validate_node_scan_args(args: argparse.Namespace) -> None:
    if args.node_null_task == "apply":
        if not args.observed_summary or not args.node_null_input:
            raise SystemExit(
                "--node-null-task apply requires --observed-summary and at least one --node-null-input"
            )
        return
    if (
        not args.prep_npz
        or not args.species_tree
        or not (args.gene_tree_glob or args.gene_tree_list)
    ):
        raise SystemExit(
            f"--node-null-task {args.node_null_task} requires --prep-npz, --species-tree, and a gene-tree input"
        )


def _run_node_scan_for_task(args: argparse.Namespace, config) -> dict:
    from orthoglmm.node_scan import (
        run_node_scan,
        run_node_scan_apply_shards,
        run_node_scan_fit_shard,
    )

    if args.node_null_task == "apply":
        return run_node_scan_apply_shards(
            observed_summary=args.observed_summary,
            node_null_inputs=args.node_null_input,
            out_prefix=args.out_prefix,
        )
    if args.node_null_task == "fit":
        return run_node_scan_fit_shard(
            prep_npz=args.prep_npz,
            species_tree=args.species_tree,
            out_prefix=args.out_prefix,
            gene_tree_glob=args.gene_tree_glob,
            gene_tree_list=args.gene_tree_list,
            config=config,
            workers=args.workers,
            worker_threads=args.worker_threads,
            shard_index=args.node_null_shard_index,
            n_shards=args.node_null_n_shards,
        )
    return run_node_scan(
        prep_npz=args.prep_npz,
        species_tree=args.species_tree,
        out_prefix=args.out_prefix,
        gene_tree_glob=args.gene_tree_glob,
        gene_tree_list=args.gene_tree_list,
        config=config,
        workers=args.workers,
        worker_threads=args.worker_threads,
    )


def cmd_node_scan(args: argparse.Namespace) -> None:
    config = _node_scan_config_from_args(args)
    _validate_node_scan_args(args)
    outputs = _run_node_scan_for_task(args, config)
    for label, path in outputs.items():
        print(f"Wrote {label}: {path}")


_SEQUENCE_TRIAGE_ARG_NAMES = (
    "prep_npz",
    "out_csv",
    "gene_tree_glob",
    "gene_tree_list",
    "species_tree",
    "orthogroup_sequences_dir",
    "targets_csv",
    "stem_clades_csv",
    "count_matrix",
    "count_matrix_sep",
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


def _sequence_triage_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in _SEQUENCE_TRIAGE_ARG_NAMES}


def cmd_flag_sequence_targets(args: argparse.Namespace) -> None:
    from orthoglmm.sequence_triage import run_sequence_triage

    out = run_sequence_triage(**_sequence_triage_kwargs(args))
    for label, path in out.items():
        print(f"Wrote sequence triage {label} to {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="orthoglmm.tools: consolidated utilities")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser(
        "evaluate-null", help="Evaluate uniformity of null-suite p-values"
    )
    p_eval.add_argument("--summary", type=Path, required=True)
    p_eval.add_argument(
        "--columns", nargs="*", default=["presence_empirical", "copynumber_empirical"]
    )
    p_eval.add_argument("--bins", type=int, default=10)
    p_eval.add_argument("--alpha", type=float, default=0.05)
    p_eval.set_defaults(func=cmd_evaluate_null)

    p_cal = sub.add_parser(
        "build-calibrator", help="Build isotonic z_beta->p calibrator from null JSONs"
    )
    p_cal.add_argument("--null-dir", type=Path, required=True)
    p_cal.add_argument("--out", type=Path, required=True)
    p_cal.set_defaults(func=cmd_build_calibrator)

    p_sum = sub.add_parser("summarize-og", help="Summarize a single OG JSON result")
    p_sum.add_argument("json_file")
    p_sum.add_argument("--alpha", type=float, default=0.05)
    p_sum.add_argument("--emp-alpha", type=float, default=0.1)
    p_sum.add_argument("--metrics_csv", type=str, default=None)
    p_sum.add_argument("--markdown", action="store_true")
    p_sum.set_defaults(func=cmd_summarize_og)

    # Node calibrator from pooled node_canary_null
    p_node = sub.add_parser(
        "build-node-calibrator",
        help="Build isotonic z_beta->p calibrator for node tests from pooled node_canary_null",
    )
    p_node.add_argument(
        "--json-glob",
        type=str,
        required=True,
        help="Glob of JSON result files containing node_canary_null",
    )
    p_node.add_argument("--out", type=Path, required=True)

    p_node.set_defaults(func=cmd_build_node_calibrator)

    p_sweep = sub.add_parser(
        "tree-sweep-summary",
        help="Summarize concordance across multiple tree/covariance runs",
    )
    p_sweep.add_argument(
        "--stats",
        nargs="+",
        required=True,
        help="Stats CSVs from different trees/covariances",
    )
    p_sweep.add_argument(
        "--labels", nargs="*", default=None, help="Optional labels matching --stats"
    )
    p_sweep.add_argument("--id-col", default="orthogroup_id")
    p_sweep.add_argument(
        "--test-col",
        default=None,
        help="Override test column (default: auto-detect test_mode/test)",
    )
    p_sweep.add_argument(
        "--test",
        default=None,
        help="Filter to a specific test name (e.g., presence, copynumber)",
    )
    p_sweep.add_argument(
        "--z-col",
        default=None,
        help="Override z column (default: auto-detect z_beta/z_score/z)",
    )
    p_sweep.add_argument("--top-k", type=int, default=1000)
    p_sweep.add_argument("--out", default=None)
    p_sweep.set_defaults(func=cmd_tree_sweep_summary)

    p_prep = sub.add_parser(
        "prep-tree",
        help="Alias, prune, and graft a species tree to match a species list",
    )
    p_prep.add_argument(
        "--species-list", required=True, help="Path to species list (one per line)."
    )
    p_prep.add_argument("--tree", required=True, help="Path to species tree (Newick).")
    p_prep.add_argument(
        "--out-tree", required=True, help="Output path for pruned/grafted tree."
    )
    p_prep.add_argument(
        "--out-species-list",
        required=True,
        help="Output path for updated species list.",
    )
    p_prep.add_argument(
        "--alias-map",
        default=None,
        help="CSV/TSV mapping file for alias -> canonical names.",
    )
    p_prep.add_argument(
        "--alias-cols", default=None, help="Mapping columns as 'alias,canonical'."
    )
    p_prep.add_argument(
        "--alias-casefold",
        action="store_true",
        help="Case-fold alias keys when matching.",
    )
    p_prep.add_argument(
        "--genus-map",
        default=None,
        help="Optional CSV/TSV mapping file for species -> genus.",
    )
    p_prep.add_argument(
        "--genus-cols", default=None, help="Genus map columns as 'species,genus'."
    )
    p_prep.add_argument(
        "--genus-casefold",
        action="store_true",
        help="Case-fold genus map keys when matching.",
    )
    p_prep.add_argument(
        "--genus-sep",
        default="_",
        help="Comma-separated genus separators (default: '_').",
    )
    p_prep.add_argument(
        "--prune-extras",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune tree tips not in species list.",
    )
    p_prep.add_argument(
        "--graft-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Graft missing species by genus match.",
    )
    p_prep.add_argument(
        "--graft-branch-length",
        type=float,
        default=None,
        help="Branch length for grafted tips (default: donor length or 1.0).",
    )
    p_prep.add_argument(
        "--donor-policy",
        choices=["first", "cycle"],
        default="cycle",
        help="Donor selection policy within genus.",
    )
    p_prep.add_argument(
        "--species-order",
        choices=["input", "tree"],
        default="input",
        help="Order of output species list.",
    )
    p_prep.add_argument(
        "--report", default=None, help="Optional report path (.csv or .json)."
    )
    p_prep.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any species remain missing after grafting.",
    )
    p_prep.set_defaults(func=cmd_prep_tree)

    p_batch = sub.add_parser(
        "tree-batch-rename",
        help="Rename/prune tips across many trees using a mapping table",
    )
    p_batch.add_argument(
        "--tree-glob", default=None, help="Glob of tree paths to process."
    )
    p_batch.add_argument(
        "--tree-list", default=None, help="Text file with tree paths (one per line)."
    )
    p_batch.add_argument(
        "--alias-map",
        required=True,
        help="CSV/TSV mapping file for alias -> canonical names.",
    )
    p_batch.add_argument(
        "--alias-cols", default=None, help="Mapping columns as 'alias,canonical'."
    )
    p_batch.add_argument(
        "--alias-casefold",
        action="store_true",
        help="Case-fold alias keys when matching.",
    )
    p_batch.add_argument(
        "--species-list", default=None, help="Optional species list to prune tips."
    )
    p_batch.add_argument(
        "--out-dir", required=True, help="Output directory for renamed trees."
    )
    p_batch.add_argument(
        "--suffix", default="_renamed", help="Suffix to append before extension."
    )
    p_batch.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs."
    )
    p_batch.add_argument("--report", default=None, help="Optional CSV report path.")
    p_batch.set_defaults(func=cmd_tree_batch_rename)

    p_sweep_run = sub.add_parser(
        "tree-sweep-run", help="Run deterministic sweeps across multiple species trees"
    )
    p_sweep_run.add_argument(
        "--trees", nargs="*", default=None, help="List of species trees (Newick)."
    )
    p_sweep_run.add_argument(
        "--tree-list", default=None, help="Text file of tree paths (one per line)."
    )
    p_sweep_run.add_argument(
        "--labels", nargs="*", default=None, help="Optional labels matching trees."
    )
    p_sweep_run.add_argument(
        "--out-dir", default="tree_sweep", help="Output directory root."
    )
    p_sweep_run.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow reusing existing per-tree directories.",
    )

    p_sweep_run.add_argument("--phenotype-file", required=True)
    p_sweep_run.add_argument("--phenotype-column", required=True)
    p_sweep_run.add_argument("--covariate-columns", nargs="*", default=None)
    p_sweep_run.add_argument("--busco-column", default=None)
    p_sweep_run.add_argument("--keep-missing", action="store_true")
    p_sweep_run.add_argument("--bridge-scale", type=float, default=5.0)
    p_sweep_run.add_argument("--bridge-r2-disable", type=float, default=0.95)
    p_sweep_run.add_argument("--pc-k", type=int, default=5)

    group = p_sweep_run.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--gene-tree-glob", default=None, help="Glob for *_tree.txt files."
    )
    group.add_argument(
        "--gene-tree-list",
        default=None,
        help="Text file with one gene tree path per line.",
    )
    group.add_argument(
        "--count-matrix", default=None, help="Gene-by-species count matrix."
    )
    p_sweep_run.add_argument("--count-matrix-sep", default=None)
    p_sweep_run.add_argument("--ridge-lambda", type=float, default=0.05)
    p_sweep_run.add_argument("--rho-blend", type=float, default=0.9)
    p_sweep_run.add_argument("--neff-threshold", type=float, default=15.0)
    p_sweep_run.add_argument("--pad-length", type=int, default=None)
    p_sweep_run.add_argument(
        "--out-format", choices=["csv", "parquet", "both"], default="csv"
    )

    p_sweep_run.add_argument(
        "--run-calibrate", action=argparse.BooleanOptionalAction, default=True
    )
    p_sweep_run.add_argument("--n-null", type=int, default=200000)
    p_sweep_run.add_argument("--top-n", type=int, default=2000)
    p_sweep_run.add_argument("--null-batch-size", type=int, default=10000)
    p_sweep_run.add_argument("--skip-null-parquet", action="store_true")
    p_sweep_run.add_argument(
        "--null-mode", choices=["pagel", "iid", "clade", "mix"], default="pagel"
    )
    p_sweep_run.add_argument("--null-mix", default=None)
    p_sweep_run.add_argument("--clade-blocks", type=int, default=16)
    p_sweep_run.add_argument("--clade-noise", type=float, default=0.1)
    p_sweep_run.add_argument("--seed", type=int, default=0)
    p_sweep_run.set_defaults(func=cmd_tree_sweep_run)

    p_trait = sub.add_parser(
        "trait-evolution",
        help="Fit continuous-trait evolution models via R (geiger/phytools).",
    )
    p_trait.add_argument("--tree", required=True)
    p_trait.add_argument("--phenotype-csv", required=True)
    p_trait.add_argument("--species-column", default="Species")
    p_trait.add_argument("--trait-column", required=True)
    p_trait.add_argument("--out-csv", required=True)
    p_trait.add_argument("--out-json", default=None)
    p_trait.add_argument("--rscript", default=None)
    p_trait.set_defaults(func=cmd_trait_evolution)

    p_resid = sub.add_parser(
        "residualize-trait", help="Residualize a trait against covariates (OLS or SMA)."
    )
    p_resid.add_argument("--input-csv", required=True)
    p_resid.add_argument("--trait-column", required=True)
    p_resid.add_argument("--covariate-columns", nargs="+", required=True)
    p_resid.add_argument("--method", choices=["ols", "sma"], default="ols")
    p_resid.add_argument("--log10-trait", action="store_true")
    p_resid.add_argument("--log10-covariates", action="store_true")
    p_resid.add_argument("--out-csv", required=True)
    p_resid.add_argument("--out-column", default=None)
    p_resid.set_defaults(func=cmd_residualize_trait)

    p_nodescan = sub.add_parser(
        "node-scan", help="Run deterministic max-stat internal-node scans."
    )
    p_nodescan.add_argument("--prep-npz", default=None)
    node_group = p_nodescan.add_mutually_exclusive_group(required=False)
    node_group.add_argument("--gene-tree-glob", default=None)
    node_group.add_argument("--gene-tree-list", default=None)
    p_nodescan.add_argument("--species-tree", default=None)
    p_nodescan.add_argument("--out-prefix", required=True)
    p_nodescan.add_argument("--node-null-perms", type=int, default=200)
    p_nodescan.add_argument("--min-clade-size", type=int, default=3)
    p_nodescan.add_argument("--min-out-size", type=int, default=10)
    p_nodescan.add_argument("--min-total-positives", type=int, default=2)
    p_nodescan.add_argument(
        "--node-prefilter-topk",
        type=int,
        default=0,
        help="Keep only the top-K nodes by cheap raw phenotype split score before full fits; 0 disables.",
    )
    p_nodescan.add_argument(
        "--node-prefilter-min-abs-score",
        type=float,
        default=0.0,
        help="Drop nodes below this cheap raw absolute split score before full fits.",
    )
    p_nodescan.add_argument(
        "--node-screen-backend", choices=["jax-ridge", "none"], default="jax-ridge"
    )
    p_nodescan.add_argument("--node-screen-topk", type=int, default=64)
    p_nodescan.add_argument("--node-screen-ridge-lambda", type=float, default=1.0)
    p_nodescan.add_argument("--node-screen-irls-steps", type=int, default=8)
    p_nodescan.add_argument(
        "--node-screen-pad-nodes",
        type=int,
        default=0,
        help="Pad node-screen columns to this count; 0 uses next power of two.",
    )
    p_nodescan.add_argument("--node-prune-similarity", type=float, default=0.95)
    p_nodescan.add_argument("--clade-blocks", type=int, default=16)
    p_nodescan.add_argument("--ridge-lambda", type=float, default=0.05)
    p_nodescan.add_argument("--focal-ridge-lambda", type=float, default=1e-4)
    p_nodescan.add_argument("--neff-threshold", type=float, default=15.0)
    p_nodescan.add_argument("--rho-blend", type=float, default=0.0)
    p_nodescan.add_argument("--pad-length", type=int, default=None)
    p_nodescan.add_argument("--seed", type=int, default=0)
    p_nodescan.add_argument(
        "--run-stepwise", action=argparse.BooleanOptionalAction, default=True
    )
    p_nodescan.add_argument("--stepwise-alpha", type=float, default=0.05)
    p_nodescan.add_argument("--max-origins", type=int, default=3)
    p_nodescan.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes across orthogroups.",
    )
    p_nodescan.add_argument(
        "--worker-threads",
        type=int,
        default=1,
        help="CPU/JAX thread budget per node-scan worker process.",
    )
    p_nodescan.add_argument(
        "--node-null-task", choices=["full", "fit", "apply"], default="full"
    )
    p_nodescan.add_argument("--node-null-shard-index", type=int, default=0)
    p_nodescan.add_argument("--node-null-n-shards", type=int, default=1)
    p_nodescan.add_argument(
        "--observed-summary",
        default=None,
        help="Observed summary CSV for --node-null-task apply.",
    )
    p_nodescan.add_argument(
        "--node-null-input",
        action="append",
        default=None,
        help="Null shard CSV/glob for --node-null-task apply; may be repeated.",
    )
    p_nodescan.set_defaults(func=cmd_node_scan)

    p_seq = sub.add_parser(
        "flag-sequence-targets", help="Flag OGs for sequence-evolution follow-up."
    )
    p_seq.add_argument("--prep-npz", required=True)
    seq_group = p_seq.add_mutually_exclusive_group(required=True)
    seq_group.add_argument("--gene-tree-glob", default=None)
    seq_group.add_argument("--gene-tree-list", default=None)
    p_seq.add_argument(
        "--species-tree",
        required=True,
        help="Species tree Newick used to normalize terminal gene-tree branch lengths.",
    )
    p_seq.add_argument(
        "--orthogroup-sequences-dir",
        required=True,
        help="Directory of OrthoFinder-style per-OG protein FASTA files.",
    )
    p_seq.add_argument("--out-csv", required=True)
    p_seq.add_argument(
        "--targets-csv",
        default=None,
        help="Optional curated sequence-follow-up target CSV sorted by best sequence-signal FDR.",
    )
    p_seq.add_argument(
        "--stem-clades-csv",
        default=None,
        help="Optional per-clade stem RER diagnostic CSV.",
    )
    p_seq.add_argument(
        "--count-matrix",
        default=None,
        help="Optional raw count matrix for secondary constant-copy metadata.",
    )
    p_seq.add_argument("--count-matrix-sep", default=None)
    p_seq.add_argument("--min-prevalence", type=float, default=0.80)
    p_seq.add_argument("--length-sd-frac", type=float, default=0.15)
    p_seq.add_argument("--rer-epsilon", type=float, default=1e-6)
    p_seq.add_argument(
        "--relaxed-max-copy",
        type=int,
        default=1,
        help="Allow near-single-copy OGs with at most this many collapsed genes per species; 1 is strict.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-species",
        type=int,
        default=0,
        help="Maximum number of species allowed to exceed one collapsed gene.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-fraction",
        type=float,
        default=0.0,
        help="Alternative fraction-based allowance for species exceeding one collapsed gene.",
    )
    p_seq.add_argument(
        "--disable-count-copy-prefilter",
        action="store_true",
        help="Do not reject by raw count matrix copy number before parsing trees; useful when raw counts include isoforms/transcripts.",
    )
    p_seq.add_argument("--stem-min-clade-size", type=int, default=2)
    p_seq.add_argument("--stem-min-out-size", type=int, default=10)
    p_seq.add_argument("--stem-min-positive-count", type=int, default=2)
    p_seq.add_argument("--stem-min-positive-fraction", type=float, default=0.80)
    p_seq.add_argument(
        "--stem-null-perms",
        type=int,
        default=0,
        help="Optional unrestricted label-shuffle permutations for stem RER max-statistic p-values.",
    )
    p_seq.add_argument("--stem-seed", type=int, default=0)
    p_seq.add_argument("--prime-fdr-alpha", type=float, default=0.05)
    p_seq.add_argument("--weak-fdr-alpha", type=float, default=0.10)
    p_seq.set_defaults(func=cmd_flag_sequence_targets)

    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
