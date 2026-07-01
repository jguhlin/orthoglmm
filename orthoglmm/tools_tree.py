"""Tree preparation and tree-sweep helpers for the consolidated tools CLI."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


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
        rows.append(
            {
                "ref": labels[0],
                "other": label,
                "n_shared": n_shared,
                "pearson_z": float(z_ref.corr(z_cur, method="pearson")),
                "spearman_z": float(z_ref.corr(z_cur, method="spearman")),
                "sign_concordance": float((np.sign(z_ref) == np.sign(z_cur)).mean()),
                "topk_overlap": _top_k_overlap(z_ref, z_cur, args.top_k),
            }
        )

    out_df = pd.DataFrame(rows)
    if args.out:
        Path(args.out).write_text(out_df.to_csv(index=False))
        print(f"Wrote sweep summary to {args.out}")
    else:
        print(out_df.to_string(index=False))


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
    for raw_src, raw_dst in df[[left, right]].itertuples(index=False, name=None):
        src = str(raw_src).strip()
        dst = str(raw_dst).strip()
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


def _load_alias_map(
    args: argparse.Namespace,
) -> tuple[dict[str, str], tuple[str, str] | None]:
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
    return alias_map, alias_cols_used


def _canonical_species_list(
    species_input: list[str], alias_map: dict[str, str], *, casefold: bool
) -> list[str]:
    species_canonical = [
        _apply_name_map(s, alias_map, casefold=casefold) for s in species_input
    ]
    seen: set[str] = set()
    duplicate_seen: set[str] = set()
    dupes: list[str] = []
    for species in species_canonical:
        if species in seen and species not in duplicate_seen:
            duplicate_seen.add(species)
            dupes.append(species)
        seen.add(species)
    if dupes:
        raise SystemExit(
            f"Species list contains duplicates after aliasing: {sorted(dupes)[:5]}"
        )
    return species_canonical


def _load_aliased_tree(
    args: argparse.Namespace, alias_map: dict[str, str]
) -> tuple[object, dict[str, str], list[str]]:
    import dendropy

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
    return tree, tree_tip_original, tree_labels


def _prune_extra_tree_tips(tree, target_set: set[str], *, enabled: bool) -> list[str]:
    pruned_labels: list[str] = []
    if not enabled:
        return pruned_labels
    to_prune = []
    for leaf in tree.leaf_node_iter():
        label = leaf.taxon.label if leaf.taxon is not None else None
        if label and label not in target_set:
            pruned_labels.append(label)
            if leaf.taxon is not None:
                to_prune.append(leaf.taxon)
    if to_prune:
        tree.prune_taxa(to_prune)
    return pruned_labels


def _load_genus_options(args: argparse.Namespace) -> tuple[dict[str, str], list[str]]:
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
    return genus_map, genus_seps


def _genus_leaf_nodes(
    tree,
    *,
    genus_map: dict[str, str],
    genus_seps: list[str],
    genus_casefold: bool,
) -> dict[str, list]:
    genus_to_nodes: dict[str, list] = {}
    for leaf in tree.leaf_node_iter():
        label = leaf.taxon.label if leaf.taxon is not None else None
        if not label:
            continue
        genus = _infer_genus(label, genus_map, genus_seps, genus_casefold)
        genus_to_nodes.setdefault(genus, []).append(leaf)
    for nodes in genus_to_nodes.values():
        nodes.sort(key=lambda n: (n.taxon.label if n.taxon else ""))
    return genus_to_nodes


def _select_graft_donor(
    genus: str,
    genus_to_nodes: dict[str, list],
    donor_idx: dict[str, int],
    donor_policy: str,
):
    donors = genus_to_nodes.get(genus) or []
    if not donors:
        return None
    if donor_policy != "cycle":
        return donors[0]
    idx = donor_idx.get(genus, 0)
    donor_idx[genus] = idx + 1
    return donors[idx % len(donors)]


def _graft_branch_length(donor, requested_length: float | None) -> float:
    if requested_length is not None:
        return float(requested_length)
    if donor.edge_length is not None:
        return float(donor.edge_length)
    return 1.0


def _attach_grafted_leaf(tree, *, species: str, donor, branch_length: float) -> str:
    import dendropy

    taxon = tree.taxon_namespace.require_taxon(label=species)
    new_node = dendropy.Node(taxon=taxon, edge_length=branch_length)
    parent = donor.parent_node
    if parent is None:
        new_root = dendropy.Node()
        tree.seed_node = new_root
        new_root.add_child(donor)
        new_root.add_child(new_node)
    else:
        parent.add_child(new_node)
    return donor.taxon.label if donor.taxon else ""


def _graft_missing_species(
    tree,
    missing: list[str],
    *,
    args: argparse.Namespace,
    genus_map: dict[str, str],
    genus_seps: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    grafted: dict[str, str] = {}
    dropped: dict[str, str] = {}
    if not args.graft_missing or not missing:
        return grafted, dropped

    genus_to_nodes = _genus_leaf_nodes(
        tree,
        genus_map=genus_map,
        genus_seps=genus_seps,
        genus_casefold=args.genus_casefold,
    )
    donor_idx: dict[str, int] = {}
    for species in missing:
        genus = _infer_genus(species, genus_map, genus_seps, args.genus_casefold)
        donor = _select_graft_donor(genus, genus_to_nodes, donor_idx, args.donor_policy)
        if donor is None:
            dropped[species] = "no_genus_match"
            continue
        grafted[species] = _attach_grafted_leaf(
            tree,
            species=species,
            donor=donor,
            branch_length=_graft_branch_length(donor, args.graft_branch_length),
        )
    return grafted, dropped


def _prep_tree_report_rows(
    *,
    species_input: list[str],
    species_canonical: list[str],
    tree_labels_before: set[str],
    final_set: set[str],
    grafted: dict[str, str],
    dropped: dict[str, str],
    pruned_labels: list[str],
    tree_tip_original: dict[str, str],
    genus_map: dict[str, str],
    genus_seps: list[str],
    genus_casefold: bool,
) -> list[dict]:
    rows: list[dict] = []
    for orig, canon in zip(species_input, species_canonical):
        genus = _infer_genus(canon, genus_map, genus_seps, genus_casefold)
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
        genus = _infer_genus(label, genus_map, genus_seps, genus_casefold)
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
    return rows


def _write_prep_tree_report(
    report_path: Path,
    *,
    rows: list[dict],
    args: argparse.Namespace,
    alias_cols_used: tuple[str, str] | None,
    species_input: list[str],
    species_out: list[str],
    pruned_labels: list[str],
    grafted: dict[str, str],
) -> None:
    if report_path.suffix.lower() != ".json":
        pd.DataFrame(rows).to_csv(report_path, index=False)
        return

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


def cmd_prep_tree(args: argparse.Namespace) -> None:
    species_input = _read_species_list(Path(args.species_list))
    if not species_input:
        raise SystemExit("Species list is empty.")

    alias_map, alias_cols_used = _load_alias_map(args)
    species_canonical = _canonical_species_list(
        species_input, alias_map, casefold=args.alias_casefold
    )
    tree, tree_tip_original, tree_labels = _load_aliased_tree(args, alias_map)

    target_set = set(species_canonical)
    tree_labels_before = set(tree_labels)
    pruned_labels = _prune_extra_tree_tips(tree, target_set, enabled=args.prune_extras)

    tree_label_set = set(_tree_leaf_labels(tree))
    genus_map, genus_seps = _load_genus_options(args)
    missing = [s for s in species_canonical if s not in tree_label_set]
    grafted, dropped = _graft_missing_species(
        tree, missing, args=args, genus_map=genus_map, genus_seps=genus_seps
    )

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
    rows = _prep_tree_report_rows(
        species_input=species_input,
        species_canonical=species_canonical,
        tree_labels_before=tree_labels_before,
        final_set=final_set,
        grafted=grafted,
        dropped=dropped,
        pruned_labels=pruned_labels,
        tree_tip_original=tree_tip_original,
        genus_map=genus_map,
        genus_seps=genus_seps,
        genus_casefold=args.genus_casefold,
    )
    _write_prep_tree_report(
        report_path,
        rows=rows,
        args=args,
        alias_cols_used=alias_cols_used,
        species_input=species_input,
        species_out=species_out,
        pruned_labels=pruned_labels,
        grafted=grafted,
    )

    print(f"Wrote tree: {args.out_tree}")
    print(f"Wrote species list: {args.out_species_list}")
    print(f"Wrote report: {report_path}")


def _iter_tree_paths(tree_glob: str | None, tree_list: str | None) -> list[Path]:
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


def _rename_tree_leaf_labels(tree, alias_map: dict[str, str], *, casefold: bool) -> int:
    renamed = 0
    for leaf in tree.leaf_node_iter():
        if leaf.taxon is None or leaf.taxon.label is None:
            continue
        orig = str(leaf.taxon.label)
        new = _apply_name_map(orig, alias_map, casefold=casefold)
        if new != orig:
            renamed += 1
            leaf.taxon.label = new
    return renamed


def _prune_tree_to_keep_set(tree, keep_set: set[str] | None) -> int:
    if keep_set is None:
        return 0
    to_prune = []
    for leaf in tree.leaf_node_iter():
        if leaf.taxon is None:
            continue
        if leaf.taxon.label not in keep_set:
            to_prune.append(leaf.taxon)
    if to_prune:
        tree.prune_taxa(to_prune)
    return len(to_prune)


def _tree_batch_output_path(tree_path: Path, out_dir: Path, suffix: str | None) -> Path:
    out_name = tree_path.stem + (suffix or "") + tree_path.suffix
    return out_dir / out_name


def _tree_batch_rename_row(
    *,
    tree_path: Path,
    out_path: Path,
    labels_before: list[str],
    labels_final: list[str],
    renamed: int,
    pruned: int,
    alias_map_path: str,
    alias_cols_used: tuple[str, str],
) -> dict:
    return {
        "tree": str(tree_path),
        "out_tree": str(out_path),
        "n_tips_before": len(labels_before),
        "n_tips_after": len(labels_final),
        "n_renamed": renamed,
        "n_pruned": pruned,
        "alias_map": alias_map_path,
        "alias_cols": ",".join(alias_cols_used),
    }


def _write_tree_batch_report(report: str | None, rows: list[dict]) -> None:
    if not report:
        return
    report_path = Path(report)
    pd.DataFrame(rows).to_csv(report_path, index=False)
    print(f"Wrote report: {report_path}")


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
        renamed = _rename_tree_leaf_labels(
            tree, alias_map, casefold=args.alias_casefold
        )
        labels_after = _tree_leaf_labels(tree)
        _ensure_unique_tree_labels(
            labels_after, f"{tree_path}: duplicate tip labels after renaming"
        )

        pruned = _prune_tree_to_keep_set(tree, keep_set)
        labels_final = _tree_leaf_labels(tree)

        out_path = _tree_batch_output_path(tree_path, out_dir, args.suffix)
        if out_path.exists() and not args.overwrite:
            raise SystemExit(f"{out_path} exists; use --overwrite to replace.")
        tree.write(path=str(out_path), schema="newick", suppress_rooting=True)

        rows.append(
            _tree_batch_rename_row(
                tree_path=tree_path,
                out_path=out_path,
                labels_before=labels_before,
                labels_final=labels_final,
                renamed=renamed,
                pruned=pruned,
                alias_map_path=str(args.alias_map),
                alias_cols_used=alias_cols_used,
            )
        )

    _write_tree_batch_report(args.report, rows)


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
