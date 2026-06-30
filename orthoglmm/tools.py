"""
Utility CLI with subcommands that consolidate analysis helpers under one entry point.

Usage examples:
- python -m orthoglmm.tools evaluate-null --summary null_suite_results/null_suite_summary.csv
- python -m orthoglmm.tools build-calibrator --null-dir null_suite --out calibrator_zbeta.json
- python -m orthoglmm.tools summarize-og OG0001234.json --markdown
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import json
import platform
import shutil
import sys
import tomllib
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from orthoglmm.statistics import (
    empirical_p_floor,
    mid_p_upper_array,
    projected_empirical_q_floor,
    required_null_pool_size_for_q_floor,
    uniform_ks,
    valid_p_mask,
)
from orthoglmm.provenance import git_state


# ---------------------------------- doctor ----------------------------------


def _doctor_status(label: str, ok: bool, detail: str = "") -> str:
    status = "OK" if ok else "FAIL"
    return f"[{status}] {label}" + (f" - {detail}" if detail else "")


def _doctor_warn(label: str, detail: str = "") -> str:
    return f"[WARN] {label}" + (f" - {detail}" if detail else "")


def _doctor_validate_sequence_config(path: str | Path) -> None:
    config = _load_config_file(path)
    allowed = set(_SEQUENCE_TRIAGE_ARG_NAMES) | _SEQUENCE_TRIAGE_CONTROL_ARGS
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_node_config(path: str | Path) -> None:
    config = _load_config_file(path)
    allowed = (
        set(_NODE_SCAN_CONFIG_ARG_NAMES)
        | set(_NODE_SCAN_RUN_ARG_NAMES)
        | _NODE_SCAN_CONTROL_ARGS
    )
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown keys: {unknown}")


def _doctor_validate_pipeline_config(path: str | Path) -> None:
    import importlib.util as importlib_util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    spec = importlib_util.spec_from_file_location(
        "_orthoglmm_doctor_pipeline", script_path
    )
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load {script_path}")
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_pipeline_config(path)


def cmd_doctor(args: argparse.Namespace) -> None:
    failures = 0
    warnings_count = 0
    print("OrthoGLMM doctor")

    for module in ("numpy", "pandas", "scipy", "dendropy", "jax"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures += 1
            print(_doctor_status(f"python module {module}", False, str(exc)))
        else:
            print(_doctor_status(f"python module {module}", True))

    try:
        importlib.import_module("pyarrow")
    except Exception as exc:
        warnings_count += 1
        print(_doctor_warn("optional python module pyarrow", str(exc)))
    else:
        print(_doctor_status("optional python module pyarrow", True))

    for command in ("diamond", "mafft", "mmseqs", "mcl"):
        path = shutil.which(command)
        if path:
            print(_doctor_status(f"optional command {command}", True, path))
        else:
            warnings_count += 1
            print(_doctor_warn(f"optional command {command}", "not found in PATH"))

    config_checks = [
        ("pipeline config", args.pipeline_config, _doctor_validate_pipeline_config),
        ("sequence config", args.sequence_config, _doctor_validate_sequence_config),
        ("node config", args.node_config, _doctor_validate_node_config),
    ]
    for label, path, validator in config_checks:
        if not path:
            continue
        try:
            validator(path)
        except Exception as exc:
            failures += 1
            print(_doctor_status(label, False, str(exc)))
        else:
            print(_doctor_status(label, True, str(path)))

    if failures:
        raise SystemExit(1)
    if warnings_count and args.strict:
        raise SystemExit(1)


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
    dupes: list[str] = []
    for species in species_canonical:
        if species in seen and species not in dupes:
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


def _graft_missing_species(
    tree,
    missing: list[str],
    *,
    args: argparse.Namespace,
    genus_map: dict[str, str],
    genus_seps: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    import dendropy

    grafted: dict[str, str] = {}
    dropped: dict[str, str] = {}
    if not args.graft_missing or not missing:
        return grafted, dropped

    genus_to_nodes: dict[str, list] = {}
    for leaf in tree.leaf_node_iter():
        label = leaf.taxon.label if leaf.taxon is not None else None
        if not label:
            continue
        genus = _infer_genus(label, genus_map, genus_seps, args.genus_casefold)
        genus_to_nodes.setdefault(genus, []).append(leaf)
    for _genus, nodes in genus_to_nodes.items():
        nodes.sort(key=lambda n: (n.taxon.label if n.taxon else ""))

    donor_idx: dict[str, int] = {}
    for species in missing:
        genus = _infer_genus(species, genus_map, genus_seps, args.genus_casefold)
        donors = genus_to_nodes.get(genus) or []
        if not donors:
            dropped[species] = "no_genus_match"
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
        taxon = tree.taxon_namespace.require_taxon(label=species)
        new_node = dendropy.Node(taxon=taxon, edge_length=float(branch_len))
        if parent is None:
            new_root = dendropy.Node()
            tree.seed_node = new_root
            new_root.add_child(donor)
            new_root.add_child(new_node)
        else:
            parent.add_child(new_node)
        grafted[species] = donor.taxon.label if donor.taxon else ""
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

    # Recompute labels after pruning
    tree_labels = _tree_leaf_labels(tree)
    tree_label_set = set(tree_labels)

    genus_map, genus_seps = _load_genus_options(args)
    missing = [s for s in species_canonical if s not in tree_label_set]
    grafted, dropped = _graft_missing_species(
        tree, missing, args=args, genus_map=genus_map, genus_seps=genus_seps
    )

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
        node_solver_backend=args.node_solver_backend,
        node_use_firth=args.node_use_firth,
        node_pql_iterations=args.node_pql_iterations,
        node_solver_maxiter=args.node_solver_maxiter,
        node_max_pql_dim=args.node_max_pql_dim,
        seed=args.seed,
        run_stepwise=args.run_stepwise,
        stepwise_alpha=args.stepwise_alpha,
        max_origins=args.max_origins,
    )


_NODE_SCAN_CONFIG_ARG_NAMES = (
    "min_clade_size",
    "min_out_size",
    "min_total_positives",
    "node_prefilter_topk",
    "node_prefilter_min_abs_score",
    "node_screen_backend",
    "node_screen_topk",
    "node_screen_ridge_lambda",
    "node_screen_irls_steps",
    "node_screen_pad_nodes",
    "node_prune_similarity",
    "node_null_perms",
    "clade_blocks",
    "ridge_lambda",
    "focal_ridge_lambda",
    "neff_threshold",
    "rho_blend",
    "pad_length",
    "node_solver_backend",
    "node_use_firth",
    "node_pql_iterations",
    "node_solver_maxiter",
    "node_max_pql_dim",
    "seed",
    "run_stepwise",
    "stepwise_alpha",
    "max_origins",
)

_NODE_SCAN_RUN_ARG_NAMES = (
    "prep_npz",
    "gene_tree_glob",
    "gene_tree_list",
    "species_tree",
    "out_prefix",
    "workers",
    "worker_threads",
    "node_null_task",
    "node_null_shard_index",
    "node_null_n_shards",
    "observed_summary",
    "node_null_input",
)

_NODE_SCAN_CONTROL_ARGS = {
    "config",
    "write_config_template",
    "orthofinder_results",
    "outdir",
    "dry_run",
}

_NODE_SCAN_DEFAULTS = {
    "min_clade_size": 3,
    "min_out_size": 10,
    "min_total_positives": 2,
    "node_prefilter_topk": 0,
    "node_prefilter_min_abs_score": 0.0,
    "node_screen_backend": "jax-ridge",
    "node_screen_topk": 64,
    "node_screen_ridge_lambda": 1.0,
    "node_screen_irls_steps": 8,
    "node_screen_pad_nodes": 0,
    "node_prune_similarity": 0.95,
    "node_null_perms": 200,
    "clade_blocks": 16,
    "ridge_lambda": 0.05,
    "focal_ridge_lambda": 1e-4,
    "neff_threshold": 15.0,
    "rho_blend": 0.0,
    "pad_length": None,
    "node_solver_backend": "auto",
    "node_use_firth": True,
    "node_pql_iterations": 3,
    "node_solver_maxiter": 1000,
    "node_max_pql_dim": 512,
    "seed": 0,
    "run_stepwise": True,
    "stepwise_alpha": 0.05,
    "max_origins": 3,
    "workers": 1,
    "worker_threads": 1,
    "node_null_task": "full",
    "node_null_shard_index": 0,
    "node_null_n_shards": 1,
    "node_null_input": None,
    "observed_summary": None,
}


def _node_scan_template(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".toml":
        return """# OrthoGLMM internal-node scan config.
# Run with:
# pixi run node-scan --config node_scan.toml --dry-run
# pixi run node-scan --config node_scan.toml

[inputs]
prep_npz = "runs/trait/prep.npz"
orthofinder_results = "Results_May11"
species_tree = "inputs/species_tree.nwk"

[outputs]
outdir = "node_scan"

[scan]
node_null_task = "full"
node_null_perms = 200
min_clade_size = 3
min_out_size = 10
min_total_positives = 2
run_stepwise = true

[performance]
workers = 8
worker_threads = 1
pad_length = 89
node_prefilter_topk = 128
node_screen_topk = 16
node_screen_pad_nodes = 128
node_solver_backend = "auto"
node_use_firth = true
node_pql_iterations = 3
node_solver_maxiter = 1000
node_max_pql_dim = 512
"""
    return """# OrthoGLMM internal-node scan config.
inputs:
  prep_npz: runs/trait/prep.npz
  orthofinder_results: Results_May11
  species_tree: inputs/species_tree.nwk
outputs:
  outdir: node_scan
scan:
  node_null_task: full
  node_null_perms: 200
  min_clade_size: 3
  min_out_size: 10
  min_total_positives: 2
  run_stepwise: true
performance:
  workers: 8
  worker_threads: 1
  pad_length: 89
  node_prefilter_topk: 128
  node_screen_topk: 16
  node_screen_pad_nodes: 128
  node_solver_backend: auto
  node_use_firth: true
  node_pql_iterations: 3
  node_solver_maxiter: 1000
  node_max_pql_dim: 512
"""


def _discover_node_scan_orthofinder_paths(args: argparse.Namespace) -> None:
    root_value = getattr(args, "orthofinder_results", None)
    if not root_value:
        return
    if getattr(args, "gene_tree_glob", None) or getattr(args, "gene_tree_list", None):
        return
    root = Path(root_value)
    tree_patterns = [
        root / "Resolved_Gene_Trees" / "OG*_tree.txt",
        root / "Resolved_Gene_Trees" / "*_tree.txt",
        root / "Gene_Trees" / "OG*_tree.txt",
        root / "Gene_Trees" / "*_tree.txt",
    ]
    for pattern in tree_patterns:
        if glob.glob(str(pattern)):
            args.gene_tree_glob = str(pattern)
            return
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


def _apply_node_scan_outdir(args: argparse.Namespace) -> None:
    outdir_value = getattr(args, "outdir", None)
    if outdir_value is None or getattr(args, "out_prefix", None) is not None:
        return
    outdir = Path(outdir_value)
    task = getattr(args, "node_null_task", None) or "full"
    if task == "fit":
        stem = f"node_fit_{int(getattr(args, 'node_null_shard_index', 0) or 0)}"
    elif task == "fit-nulls":
        stem = f"node_null_{int(getattr(args, 'node_null_shard_index', 0) or 0)}"
    elif task == "apply":
        stem = "node_scan_applied"
    elif int(getattr(args, "node_null_perms", 200) or 0) == 0:
        stem = "node_observed"
    else:
        stem = "node_scan"
    args.out_prefix = str(outdir / stem)


def _resolved_node_scan_config(args: argparse.Namespace) -> dict[str, object]:
    keys = sorted(
        set(_NODE_SCAN_CONFIG_ARG_NAMES)
        | set(_NODE_SCAN_RUN_ARG_NAMES)
        | _NODE_SCAN_CONTROL_ARGS
    )
    return {key: getattr(args, key, None) for key in keys}


def _prepare_node_scan_args(args: argparse.Namespace) -> None:
    if args.write_config_template:
        path = Path(args.write_config_template)
        path.write_text(_node_scan_template(path), encoding="utf-8")
        raise SystemExit(0)

    if args.config:
        config = _load_config_file(args.config)
        allowed = (
            set(_NODE_SCAN_CONFIG_ARG_NAMES)
            | set(_NODE_SCAN_RUN_ARG_NAMES)
            | _NODE_SCAN_CONTROL_ARGS
        )
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise SystemExit(f"Unknown node-scan config keys: {unknown}")
        for name, value in config.items():
            if getattr(args, name, None) is None:
                setattr(args, name, value)
            elif (
                name in {"run_stepwise", "dry_run"}
                and value
                and not getattr(args, name)
            ):
                setattr(args, name, bool(value))

    for name, value in _NODE_SCAN_DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

    _discover_node_scan_orthofinder_paths(args)
    _apply_node_scan_outdir(args)


def _validate_node_scan_args(args: argparse.Namespace) -> None:
    if not args.out_prefix:
        raise SystemExit(
            "--node-scan requires --out-prefix or --outdir via CLI or --config"
        )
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
        run_node_scan_null_shard,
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
    if args.node_null_task == "fit-nulls":
        return run_node_scan_null_shard(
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
    _prepare_node_scan_args(args)
    if getattr(args, "dry_run", False):
        print(json.dumps(_resolved_node_scan_config(args), indent=2, sort_keys=True))
        return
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

_SEQUENCE_TRIAGE_REQUIRED_ARGS = (
    "prep_npz",
    "out_csv",
    "species_tree",
    "orthogroup_sequences_dir",
)

_SEQUENCE_TRIAGE_CONTROL_ARGS = {
    "config",
    "write_config_template",
    "strict_single_copy",
    "orthofinder_results",
    "outdir",
    "dry_run",
}

_SEQUENCE_TRIAGE_DEFAULTS = {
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


def _sequence_triage_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        name: getattr(args, name, _SEQUENCE_TRIAGE_DEFAULTS.get(name))
        for name in _SEQUENCE_TRIAGE_ARG_NAMES
    }


def _flatten_config(data: dict, *, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in data.items():
        key_s = str(key).replace("-", "_")
        if isinstance(value, dict):
            flat.update(_flatten_config(value, prefix=f"{prefix}{key_s}."))
        else:
            flat[key_s] = value
    return flat


def _load_config_file(path: str | Path) -> dict[str, object]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(text)
    elif suffix in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text)
    elif suffix == ".json":
        data = json.loads(text)
    else:
        raise SystemExit(
            f"Unsupported config extension for {config_path}; use .toml, .yaml, .yml, or .json."
        )
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config file must contain a mapping: {config_path}")
    return _flatten_config(data)


def _sequence_triage_template(path: str | Path) -> str:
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


def _discover_sequence_triage_orthofinder_paths(args: argparse.Namespace) -> None:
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


def _apply_sequence_triage_outdir(args: argparse.Namespace) -> None:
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


def _resolved_sequence_triage_config(args: argparse.Namespace) -> dict[str, object]:
    keys = sorted(set(_SEQUENCE_TRIAGE_ARG_NAMES) | _SEQUENCE_TRIAGE_CONTROL_ARGS)
    return {key: getattr(args, key, None) for key in keys}


def _prepare_sequence_triage_args(args: argparse.Namespace) -> None:
    if args.write_config_template:
        path = Path(args.write_config_template)
        path.write_text(_sequence_triage_template(path), encoding="utf-8")
        raise SystemExit(0)

    if args.config:
        config = _load_config_file(args.config)
        allowed = set(_SEQUENCE_TRIAGE_ARG_NAMES) | _SEQUENCE_TRIAGE_CONTROL_ARGS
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

    _discover_sequence_triage_orthofinder_paths(args)
    _apply_sequence_triage_outdir(args)

    for name, value in _SEQUENCE_TRIAGE_DEFAULTS.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

    if args.strict_single_copy:
        args.relaxed_max_copy = 1
        args.relaxed_max_multicopy_species = 0
        args.relaxed_max_multicopy_fraction = 0.0
        args.disable_count_copy_prefilter = False

    missing = [
        name
        for name in _SEQUENCE_TRIAGE_REQUIRED_ARGS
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

    _prepare_sequence_triage_args(args)
    if getattr(args, "dry_run", False):
        print(
            json.dumps(_resolved_sequence_triage_config(args), indent=2, sort_keys=True)
        )
        return
    out = run_sequence_triage(**_sequence_triage_kwargs(args))
    for label, path in out.items():
        print(f"Wrote sequence triage {label} to {path}")


def cmd_annotate_pfam(args: argparse.Namespace) -> None:
    from orthoglmm.pfam_annotation import annotate_pfam_outputs

    outputs = annotate_pfam_outputs(
        results=args.results,
        orthofinder=args.orthofinder,
        pfam_domtblout=args.pfam_domtblout,
        pfam_hmm_dat=args.pfam_hmm_dat,
        out=args.out,
        argv=sys.argv,
    )
    for key, value in outputs.items():
        if isinstance(value, list):
            for item in value:
                print(f"Wrote Pfam {key}: {item}")
        else:
            print(f"Wrote Pfam {key}: {value}")


def cmd_make_og_reps(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import write_og_representatives

    outputs = write_og_representatives(
        orthofinder=args.orthofinder,
        proteins=args.proteins,
        out=args.out,
        small_og_threshold=args.small_og_threshold,
        large_representatives=args.large_representatives,
        min_length=args.min_length,
    )
    print(f"Wrote OG representatives: {outputs['fasta']}")
    print(f"Wrote representative metadata: {outputs['metadata']}")
    print(f"Wrote missing protein report: {outputs['missing']}")


def cmd_build_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mmseqs_build_links

    if args.engine != "mmseqs2":
        raise SystemExit(f"Unsupported OG-link engine: {args.engine}")
    out = run_mmseqs_build_links(
        og_reps=args.og_reps,
        out=args.out,
        mmseqs=args.mmseqs_bin,
        evalue_max=args.evalue,
        bitscore_min=args.bitscore,
        query_coverage_min=args.query_coverage,
        target_coverage_min=args.target_coverage,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG links: {out}")


def cmd_cluster_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mcl_cluster_links

    if args.engine != "mcl":
        raise SystemExit(f"Unsupported OG-link clustering engine: {args.engine}")
    out = run_mcl_cluster_links(
        links=args.links,
        out=args.out,
        mcl=args.mcl_bin,
        inflation=args.inflation,
        include_singletons=args.include_singletons,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG meta-families: {out}")


def cmd_make_meta_features(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import make_meta_feature_matrices

    outputs = make_meta_feature_matrices(
        orthofinder=args.orthofinder,
        meta_families=args.meta_families,
        out=args.out,
        pfam_feature_summary=args.pfam_feature_summary,
        count_matrix=args.count_matrix,
        count_matrix_cache=args.count_matrix_cache,
        count_matrix_sep=args.count_matrix_sep,
        matrix_read_batch_size=args.matrix_read_batch_size,
    )
    for key, value in outputs.items():
        print(f"Wrote {key}: {value}")


def _load_run_ridge_solver_module():
    import importlib.util as importlib_util

    name = "orthoglmm_run_ridge_solver_script"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_ridge_solver.py"
    )
    spec = importlib_util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {script_path}")
    module = importlib_util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _scan_feature_metadata_path(args: argparse.Namespace) -> str | None:
    return args.feature_metadata


def cmd_scan(args: argparse.Namespace) -> None:
    solver = _load_run_ridge_solver_module()
    feature_metadata = _scan_feature_metadata_path(args)
    argv = [
        "--prep-npz",
        args.prep_npz,
        "--feature-matrix",
        args.feature_matrix,
        "--feature-matrix-sep",
        args.feature_matrix_sep,
        "--ridge-lambda",
        str(args.ridge_lambda),
        "--neff-threshold",
        str(args.neff_threshold),
        "--rho-blend",
        str(args.rho_blend),
        "--pad-length",
        str(args.pad_length),
        "--chunk-index",
        str(args.chunk_index),
        "--n-chunks",
        str(args.n_chunks),
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--out-format",
        args.out_format,
        "--out-csv",
        args.out_csv,
        "--out-meta",
        args.out_meta,
    ]
    if feature_metadata:
        argv.extend(["--feature-metadata", feature_metadata])
    if args.feature_type:
        argv.extend(["--feature-type", args.feature_type])
    if args.feature_matrix_read_chunksize:
        argv.extend(
            [
                "--feature-matrix-read-chunksize",
                str(args.feature_matrix_read_chunksize),
            ]
        )
    if args.matrix_cache:
        argv.extend(["--matrix-cache", args.matrix_cache])
    if args.build_matrix_cache:
        argv.append("--build-matrix-cache")
    if args.matrix_read_batch_size:
        argv.extend(["--matrix-read-batch-size", str(args.matrix_read_batch_size)])
    if args.matrix_cache_layout:
        argv.extend(["--matrix-cache-layout", args.matrix_cache_layout])
    if args.solver_backend:
        argv.extend(["--solver-backend", args.solver_backend])
    if args.max_pql_dim is not None:
        argv.extend(["--max-pql-dim", str(args.max_pql_dim)])
    if args.screen_batch_size is not None:
        argv.extend(["--screen-batch-size", str(args.screen_batch_size)])
    if args.pql_iterations is not None:
        argv.extend(["--pql-iterations", str(args.pql_iterations)])
    if args.solver_maxiter is not None:
        argv.extend(["--solver-maxiter", str(args.solver_maxiter)])
    if args.firth_policy:
        argv.extend(["--firth-policy", args.firth_policy])
    if args.firth_max_iter is not None:
        argv.extend(["--firth-max-iter", str(args.firth_max_iter)])
    if args.firth_tol is not None:
        argv.extend(["--firth-tol", str(args.firth_tol)])
    if args.auto_rho:
        argv.append("--auto-rho")
    if args.resume:
        argv.append("--resume")
    if args.checkpoint_path:
        argv.extend(["--checkpoint-path", args.checkpoint_path])
    if args.dry_run:
        print("Dry run: would run ridge solver")
        print(" ".join(argv))
        return
    solver.main(solver.build_parser().parse_args(argv))


def _orthoglmm_version() -> str:
    try:
        from importlib.metadata import version

        return version("orthoglmm")
    except Exception:
        return "unknown"


def cmd_version(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    git = git_state(repo_root)
    print(f"orthoglmm { _orthoglmm_version() }")
    print(f"python {platform.python_version()}")
    if git.get("head"):
        dirty = " dirty" if git.get("dirty") else ""
        print(f"git {git.get('head')}{dirty}")


def cmd_make_tasks(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import write_solver_null_manifest

    outputs = write_solver_null_manifest(
        calibrate_args=args.calibrate_args,
        task_output_dir=args.task_output_dir,
    )
    print(f"Wrote task manifest: {outputs['manifest']}")
    print(f"Wrote task table: {outputs['task_table']}")


def cmd_run_tasks(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import read_manifest, run_manifest_fit

    manifest = read_manifest(args.task_manifest)
    selected = args.chunk_indices or ",".join(str(i) for i in manifest["chunk_indices"])
    if args.dry_run:
        paths = run_manifest_fit(
            manifest_path=args.task_manifest,
            chunk_indices=args.chunk_indices,
            workers=args.workers,
            resume=args.resume,
            dry_run=True,
        )
        print(
            "Dry run: would run solver-null fit "
            f"chunks={selected} workers={args.workers or manifest.get('solver_null_workers', 1)}"
        )
        for path in paths:
            print(f"  output: {path}")
        return
    paths = run_manifest_fit(
        manifest_path=args.task_manifest,
        chunk_indices=args.chunk_indices,
        workers=args.workers,
        resume=args.resume,
    )
    for path in paths:
        print(f"Wrote solver-null chunk: {path}")


def cmd_merge_null(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import merge_manifest_nulls

    out = merge_manifest_nulls(manifest_path=args.task_manifest, out=args.out)
    print(f"Wrote merged nulls: {out}")


def cmd_apply_null(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import (
        args_from_manifest,
        load_calibrate_module,
        manifest_chunk_paths,
        read_manifest,
    )

    manifest = read_manifest(args.task_manifest)
    cal = load_calibrate_module()
    cal_args = args_from_manifest(manifest)
    cal_args.solver_null_task = "apply"
    cal_args.solver_null_input = (
        list(args.null_input)
        if args.null_input
        else [str(path) for path in manifest_chunk_paths(manifest)]
    )
    if args.out_prefix:
        cal_args.out_prefix = args.out_prefix
    if args.dry_run:
        print(
            "Dry run: would apply solver-null shards "
            f"inputs={cal_args.solver_null_input} out_prefix={cal_args.out_prefix}"
        )
        return
    cal.main(cal_args)


def cmd_plan_adaptive_nulls(args: argparse.Namespace) -> None:
    from orthoglmm.task_manifest import plan_adaptive_nulls

    outputs = plan_adaptive_nulls(
        results=args.results,
        task_manifest=args.task_manifest,
        task_output_dir=args.task_output_dir,
        target_fdr=args.target_fdr,
        target_resolved_hits=args.target_resolved_hits,
        max_null_pool_size=args.max_null_pool_size,
        safety_margin=args.safety_margin,
        raw_rank_col=args.raw_rank_col,
        seed_offset=args.seed_offset,
    )
    print(f"Wrote adaptive pool plan: {outputs['pool_plan']}")
    print(f"Wrote adaptive pool targets: {outputs['pool_targets']}")
    if outputs["manifest"] is None:
        print("No additional null tasks are required for the requested target.")
    else:
        print(f"Wrote adaptive task manifest: {outputs['manifest']}")
        print(f"Wrote adaptive task table: {outputs['task_table']}")


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.fillna("NA").value_counts().items()}


def _read_table_auto(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def _expand_table_inputs(inputs: Iterable[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        text = str(item)
        matches = sorted(Path(p) for p in glob.glob(text))
        paths.extend(matches if matches else [Path(text)])
    return paths


def _safe_numeric(values) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors="coerce")


def _null_depth_manual_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    current_q = float(args.current_q_floor)
    current_n = int(args.current_null_pool_size)
    reps = max(1, int(args.reps_per_bin))
    rows: list[dict[str, object]] = []
    for target_q in args.target_q:
        required_n = required_null_pool_size_for_q_floor(
            current_q, current_n, float(target_q)
        )
        recommended_n = (
            int(np.ceil(required_n * (1.0 + float(args.safety_margin))))
            if required_n >= 0
            else -1
        )
        additional_n = max(0, required_n - current_n) if required_n >= 0 else -1
        recommended_additional_n = (
            max(0, recommended_n - current_n) if recommended_n >= 0 else -1
        )
        rows.append(
            {
                "source": "manual",
                "test_mode": args.test_mode or "NA",
                "calibration_bin": args.calibration_bin or "NA",
                "row_count": 0,
                "current_min_empirical_q": current_q,
                "current_min_empirical_p": np.nan,
                "current_null_pool_size": current_n,
                "current_empirical_p_floor": empirical_p_floor(current_n),
                "target_q_floor": float(target_q),
                "required_null_pool_size": required_n,
                "required_reps_per_bin": reps,
                "required_perms_at_reps_per_bin": (
                    int(np.ceil(required_n / reps)) if required_n >= 0 else -1
                ),
                "safety_margin": float(args.safety_margin),
                "recommended_null_pool_size": recommended_n,
                "recommended_perms_at_reps_per_bin": (
                    int(np.ceil(recommended_n / reps)) if recommended_n >= 0 else -1
                ),
                "current_meets_target": bool(current_q <= float(target_q)),
                "additional_null_pool_size": additional_n,
                "additional_perms_at_reps_per_bin": (
                    int(np.ceil(additional_n / reps)) if additional_n >= 0 else -1
                ),
                "recommended_additional_null_pool_size": recommended_additional_n,
                "recommended_additional_perms_at_reps_per_bin": (
                    int(np.ceil(recommended_additional_n / reps))
                    if recommended_additional_n >= 0
                    else -1
                ),
                "projected_q_floor_at_required": (
                    projected_empirical_q_floor(current_q, current_n, required_n)
                    if required_n >= 0
                    else np.nan
                ),
            }
        )
    return rows


def _null_depth_table_rows(
    source: Path,
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    q_col = args.q_col
    p_col = args.p_col
    pool_col = args.pool_col
    missing = [col for col in [q_col, pool_col] if col not in df.columns]
    if missing:
        raise SystemExit(f"{source}: missing required columns: {', '.join(missing)}")

    group_cols = [
        col
        for col in [args.test_col, args.bin_col, pool_col]
        if col and col in df.columns
    ]
    if not group_cols:
        group_cols = [pool_col]

    reps = max(1, int(args.reps_per_bin))
    q_values = _safe_numeric(df[q_col])
    p_values = _safe_numeric(df[p_col]) if p_col in df.columns else None
    pools = _safe_numeric(df[pool_col])
    work = df.copy()
    work["__q"] = q_values
    work["__pool"] = pools
    if p_values is not None:
        work["__p"] = p_values
    work = work[np.isfinite(work["__q"]) & np.isfinite(work["__pool"])]
    work = work[(work["__q"] >= 0.0) & (work["__q"] <= 1.0) & (work["__pool"] >= 0)]
    if work.empty:
        return []

    rows: list[dict[str, object]] = []
    grouped = work.groupby(group_cols, dropna=False, sort=True)
    for key, sub in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        key_map = dict(zip(group_cols, key_tuple))
        current_q = float(sub["__q"].min())
        pool_size = int(np.nanmax(sub["__pool"]))
        min_p = float(sub["__p"].min()) if "__p" in sub.columns else np.nan
        base = {
            "source": str(source),
            "test_mode": str(key_map.get(args.test_col, "NA")),
            "calibration_bin": str(key_map.get(args.bin_col, "NA")),
            "row_count": int(len(sub)),
            "current_min_empirical_q": current_q,
            "current_min_empirical_p": min_p,
            "current_null_pool_size": pool_size,
            "current_empirical_p_floor": empirical_p_floor(pool_size),
        }
        for target_q in args.target_q:
            required_n = required_null_pool_size_for_q_floor(
                current_q, pool_size, float(target_q)
            )
            recommended_n = (
                int(np.ceil(required_n * (1.0 + float(args.safety_margin))))
                if required_n >= 0
                else -1
            )
            additional_n = max(0, required_n - pool_size) if required_n >= 0 else -1
            recommended_additional_n = (
                max(0, recommended_n - pool_size) if recommended_n >= 0 else -1
            )
            rows.append(
                {
                    **base,
                    "target_q_floor": float(target_q),
                    "required_null_pool_size": required_n,
                    "required_reps_per_bin": reps,
                    "required_perms_at_reps_per_bin": (
                        int(np.ceil(required_n / reps)) if required_n >= 0 else -1
                    ),
                    "safety_margin": float(args.safety_margin),
                    "recommended_null_pool_size": recommended_n,
                    "recommended_perms_at_reps_per_bin": (
                        int(np.ceil(recommended_n / reps)) if recommended_n >= 0 else -1
                    ),
                    "current_meets_target": bool(current_q <= float(target_q)),
                    "additional_null_pool_size": additional_n,
                    "additional_perms_at_reps_per_bin": (
                        int(np.ceil(additional_n / reps)) if additional_n >= 0 else -1
                    ),
                    "recommended_additional_null_pool_size": recommended_additional_n,
                    "recommended_additional_perms_at_reps_per_bin": (
                        int(np.ceil(recommended_additional_n / reps))
                        if recommended_additional_n >= 0
                        else -1
                    ),
                    "projected_q_floor_at_required": (
                        projected_empirical_q_floor(current_q, pool_size, required_n)
                        if required_n >= 0
                        else np.nan
                    ),
                }
            )
    return rows


def cmd_predict_null_depth(args: argparse.Namespace) -> None:
    if float(args.safety_margin) < 0.0:
        raise SystemExit("--safety-margin must be non-negative")
    if int(args.reps_per_bin) <= 0:
        raise SystemExit("--reps-per-bin must be positive")
    if any(float(target) <= 0.0 or float(target) > 1.0 for target in args.target_q):
        raise SystemExit("--target-q values must be in (0, 1]")

    rows: list[dict[str, object]] = []
    if args.results:
        for path in _expand_table_inputs(args.results):
            if not path.exists():
                raise SystemExit(f"Results table not found: {path}")
            rows.extend(_null_depth_table_rows(path, _read_table_auto(path), args))
    else:
        if args.current_q_floor is None or args.current_null_pool_size is None:
            raise SystemExit(
                "Provide --results, or provide both --current-q-floor and "
                "--current-null-pool-size for manual projection."
            )
        rows.extend(_null_depth_manual_rows(args))

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise SystemExit("No finite empirical q/null-pool rows were available")
    sort_cols = [
        col
        for col in ["source", "test_mode", "calibration_bin", "target_q_floor"]
        if col in out_df.columns
    ]
    out_df = out_df.sort_values(sort_cols).reset_index(drop=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".parquet":
            out_df.to_parquet(out, index=False)
        else:
            out_df.to_csv(out, index=False)
        print(f"Wrote null-depth projection: {out}")
    else:
        print(out_df.to_csv(index=False), end="")


def cmd_summarize(args: argparse.Namespace) -> None:
    df = _read_table_auto(args.results)
    summary: dict[str, object] = {
        "results": str(args.results),
        "row_count": int(len(df)),
        "columns": list(df.columns),
    }
    for col in ["test_mode", "calibration_status", "convergence_status"]:
        if col in df.columns:
            summary[f"{col}_counts"] = _value_counts(df[col])
    for col in ["empirical_p", "empirical_q", "p_val_calibrated", "fdr"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = {
                "finite": int(np.isfinite(vals).sum()),
                "min": float(np.nanmin(vals)) if np.isfinite(vals).any() else None,
                "max": float(np.nanmax(vals)) if np.isfinite(vals).any() else None,
            }
    for col in ["calibration_null_pool_size", "n_null_replicates"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            summary[col] = {
                "min": int(np.nanmin(vals)) if np.isfinite(vals).any() else None,
                "max": int(np.nanmax(vals)) if np.isfinite(vals).any() else None,
            }
    hash_cols = [
        col
        for col in [
            "settings_hash",
            "task_manifest_hash",
            "tree_hash",
            "trait_hash",
            "covariate_hash",
            "feature_matrix_hash",
        ]
        if col in df.columns
    ]
    summary["hash_columns"] = {
        col: sorted(str(x) for x in df[col].dropna().unique()) for col in hash_cols
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote summary: {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="orthoglmm.tools: consolidated utilities")
    p.add_argument(
        "--version",
        action="version",
        version=f"orthoglmm {_orthoglmm_version()}",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_version = sub.add_parser(
        "version", help="Report OrthoGLMM version and git state."
    )
    p_version.set_defaults(func=cmd_version)

    p_doctor = sub.add_parser(
        "doctor", help="Check local environment and TOML/YAML/JSON run configs."
    )
    p_doctor.add_argument("--pipeline-config", default=None)
    p_doctor.add_argument("--sequence-config", default=None)
    p_doctor.add_argument("--node-config", default=None)
    p_doctor.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings such as missing optional external commands as failures.",
    )
    p_doctor.set_defaults(func=cmd_doctor)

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

    p_pfam = sub.add_parser(
        "annotate-pfam",
        help="Append Pfam/HMMER domain summaries to OrthoGLMM result CSVs.",
    )
    p_pfam.add_argument(
        "--results",
        required=True,
        help="Result CSV or directory of result CSVs with feature_id or orthogroup_id columns.",
    )
    p_pfam.add_argument(
        "--orthofinder",
        required=True,
        help="OrthoFinder Results_* directory containing Orthogroups/HOG tables.",
    )
    p_pfam.add_argument(
        "--pfam-domtblout",
        required=True,
        help="HMMER hmmscan --domtblout file, preferably generated with --cut_ga.",
    )
    p_pfam.add_argument(
        "--pfam-hmm-dat",
        required=True,
        help="Pfam-A.hmm.dat metadata file for names/descriptions/accessions.",
    )
    p_pfam.add_argument("--out", required=True, help="Output directory.")
    p_pfam.set_defaults(func=cmd_annotate_pfam)

    p_reps = sub.add_parser(
        "make-og-reps",
        help="Select OrthoFinder OG representative proteins for meta-family links.",
    )
    p_reps.add_argument("--orthofinder", required=True)
    p_reps.add_argument("--proteins", required=True)
    p_reps.add_argument("--out", required=True)
    p_reps.add_argument("--small-og-threshold", type=int, default=20)
    p_reps.add_argument("--large-representatives", type=int, default=5)
    p_reps.add_argument("--min-length", type=int, default=30)
    p_reps.set_defaults(func=cmd_make_og_reps)

    p_links = sub.add_parser(
        "build-og-links",
        help="Build similarity-derived OG-OG links from representative proteins.",
    )
    p_links.add_argument("--og-reps", required=True)
    p_links.add_argument("--engine", choices=["mmseqs2"], default="mmseqs2")
    p_links.add_argument("--out", required=True)
    p_links.add_argument("--mmseqs-bin", default="mmseqs")
    p_links.add_argument("--tmp-dir", default=None)
    p_links.add_argument("--evalue", type=float, default=1e-5)
    p_links.add_argument("--bitscore", type=float, default=50.0)
    p_links.add_argument("--query-coverage", type=float, default=0.4)
    p_links.add_argument("--target-coverage", type=float, default=0.4)
    p_links.set_defaults(func=cmd_build_og_links)

    p_cluster = sub.add_parser(
        "cluster-og-links",
        help="Cluster OG-OG similarity links into meta-families with MCL.",
    )
    p_cluster.add_argument("--links", required=True)
    p_cluster.add_argument("--engine", choices=["mcl"], default="mcl")
    p_cluster.add_argument("--out", required=True)
    p_cluster.add_argument("--mcl-bin", default="mcl")
    p_cluster.add_argument("--inflation", type=float, default=2.0)
    p_cluster.add_argument("--include-singletons", action="store_true")
    p_cluster.add_argument("--tmp-dir", default=None)
    p_cluster.set_defaults(func=cmd_cluster_og_links)

    p_meta = sub.add_parser(
        "make-meta-features",
        help="Build meta-family feature matrices from clustered OG links.",
    )
    p_meta.add_argument("--orthofinder", required=True)
    p_meta.add_argument("--meta-families", required=True)
    p_meta.add_argument("--out", required=True)
    p_meta.add_argument("--pfam-feature-summary", default=None)
    p_meta.add_argument("--count-matrix", default=None)
    p_meta.add_argument("--count-matrix-cache", default=None)
    p_meta.add_argument("--count-matrix-sep", default="\t")
    p_meta.add_argument("--matrix-read-batch-size", type=int, default=20000)
    p_meta.set_defaults(func=cmd_make_meta_features)

    p_scan = sub.add_parser(
        "scan",
        help="Run the deterministic solver on an existing feature matrix.",
    )
    p_scan.add_argument("--prep-npz", required=True)
    p_scan.add_argument("--feature-matrix", required=True)
    p_scan.add_argument("--feature-matrix-sep", default="\t")
    p_scan.add_argument("--feature-metadata", default=None)
    p_scan.add_argument("--feature-type", default=None)
    p_scan.add_argument("--feature-matrix-read-chunksize", type=int, default=20000)
    p_scan.add_argument("--matrix-cache", default=None)
    p_scan.add_argument("--build-matrix-cache", action="store_true")
    p_scan.add_argument("--matrix-read-batch-size", type=int, default=20000)
    p_scan.add_argument(
        "--matrix-cache-layout", choices=["dense", "sparse"], default="dense"
    )
    p_scan.add_argument("--ridge-lambda", type=float, default=0.25)
    p_scan.add_argument("--neff-threshold", type=float, default=15.0)
    p_scan.add_argument("--rho-blend", type=float, default=0.0)
    p_scan.add_argument("--auto-rho", action="store_true")
    p_scan.add_argument(
        "--solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge", "pc_score", "reverse_score"],
        default="auto",
    )
    p_scan.add_argument("--max-pql-dim", type=int, default=512)
    p_scan.add_argument("--screen-batch-size", type=int, default=200)
    p_scan.add_argument("--pql-iterations", type=int, default=3)
    p_scan.add_argument("--solver-maxiter", type=int, default=1000)
    p_scan.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
    )
    p_scan.add_argument("--firth-max-iter", type=int, default=25)
    p_scan.add_argument("--firth-tol", type=float, default=1e-5)
    p_scan.add_argument("--pad-length", type=int, default=0)
    p_scan.add_argument("--chunk-index", type=int, default=0)
    p_scan.add_argument("--n-chunks", type=int, default=1)
    p_scan.add_argument("--checkpoint-every", type=int, default=500)
    p_scan.add_argument("--checkpoint-path", default=None)
    p_scan.add_argument("--resume", action="store_true")
    p_scan.add_argument(
        "--out-format", choices=["csv", "parquet", "both"], default="csv"
    )
    p_scan.add_argument("--out-csv", required=True)
    p_scan.add_argument("--out-meta", required=True)
    p_scan.add_argument("--dry-run", action="store_true")
    p_scan.set_defaults(func=cmd_scan)

    p_make = sub.add_parser(
        "make-tasks",
        help="Create a solver-null calibration task manifest without running null fits.",
    )
    p_make.add_argument("--task-output-dir", required=True)
    p_make.add_argument("calibrate_args", nargs=argparse.REMAINDER)
    p_make.set_defaults(func=cmd_make_tasks)

    p_run = sub.add_parser(
        "run-tasks",
        help="Run solver-null fit chunks described by a task manifest.",
    )
    p_run.add_argument("--task-manifest", required=True)
    p_run.add_argument("--chunk-indices", default=None)
    p_run.add_argument("--workers", type=int, default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=cmd_run_tasks)

    p_merge = sub.add_parser(
        "merge-null",
        help="Validate and merge solver-null chunks from a task manifest.",
    )
    p_merge.add_argument("--task-manifest", required=True)
    p_merge.add_argument("--out", required=True)
    p_merge.set_defaults(func=cmd_merge_null)

    p_apply = sub.add_parser(
        "apply-null",
        help="Apply solver-null chunks from a task manifest to observed results.",
    )
    p_apply.add_argument("--task-manifest", required=True)
    p_apply.add_argument("--out-prefix", default=None)
    p_apply.add_argument("--null-input", action="append", default=None)
    p_apply.add_argument("--dry-run", action="store_true")
    p_apply.set_defaults(func=cmd_apply_null)

    p_adapt = sub.add_parser(
        "plan-adaptive-nulls",
        help="Plan additional solver-null depth for under-resolved calibrated pools.",
    )
    p_adapt.add_argument("--results", required=True)
    p_adapt.add_argument("--task-manifest", required=True)
    p_adapt.add_argument("--task-output-dir", required=True)
    p_adapt.add_argument("--target-fdr", type=float, default=0.05)
    p_adapt.add_argument("--target-resolved-hits", type=int, default=1000)
    p_adapt.add_argument("--max-null-pool-size", type=int, default=50000)
    p_adapt.add_argument("--safety-margin", type=float, default=0.05)
    p_adapt.add_argument("--raw-rank-col", default="auto")
    p_adapt.add_argument("--seed-offset", type=int, default=1_000_003)
    p_adapt.set_defaults(func=cmd_plan_adaptive_nulls)

    p_depth = sub.add_parser(
        "predict-null-depth",
        help="Project null draws needed to move empirical q-floors below targets.",
    )
    p_depth.add_argument(
        "--results",
        nargs="*",
        default=None,
        help="Calibrated result CSV/parquet tables or globs.",
    )
    p_depth.add_argument(
        "--target-q",
        type=float,
        nargs="+",
        default=[0.10, 0.05, 0.01],
        help="Target empirical q-floor values.",
    )
    p_depth.add_argument(
        "--reps-per-bin",
        type=int,
        default=10,
        help="Representative features per bin for converting null pool size to permutations.",
    )
    p_depth.add_argument(
        "--safety-margin",
        type=float,
        default=0.05,
        help="Fractional overshoot applied to recommended null depth (default: 0.05).",
    )
    p_depth.add_argument("--q-col", default="empirical_q")
    p_depth.add_argument("--p-col", default="empirical_p")
    p_depth.add_argument("--pool-col", default="calibration_null_pool_size")
    p_depth.add_argument("--test-col", default="test_mode")
    p_depth.add_argument("--bin-col", default="calibration_bin")
    p_depth.add_argument(
        "--current-q-floor",
        type=float,
        default=None,
        help="Manual mode: current minimum empirical q/floor.",
    )
    p_depth.add_argument(
        "--current-null-pool-size",
        type=int,
        default=None,
        help="Manual mode: current null pool size.",
    )
    p_depth.add_argument("--test-mode", default=None, help="Manual mode label.")
    p_depth.add_argument("--calibration-bin", default=None, help="Manual mode label.")
    p_depth.add_argument(
        "--out",
        default=None,
        help="Output CSV or parquet. Defaults to CSV on stdout.",
    )
    p_depth.set_defaults(func=cmd_predict_null_depth)

    p_summary = sub.add_parser(
        "summarize",
        help="Summarize calibrated OrthoGLMM result tables and QC/provenance fields.",
    )
    p_summary.add_argument("--results", required=True)
    p_summary.add_argument("--out", required=True)
    p_summary.set_defaults(func=cmd_summarize)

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
    p_nodescan.add_argument("--config", default=None)
    p_nodescan.add_argument(
        "--write-config-template",
        default=None,
        help="Write a starter TOML/YAML config and exit. TOML is recommended.",
    )
    p_nodescan.add_argument(
        "--orthofinder-results",
        default=None,
        help="OrthoFinder Results_* directory; per-OG tree paths are discovered automatically.",
    )
    p_nodescan.add_argument(
        "--outdir",
        default=None,
        help="Output directory; fills a standard out-prefix for the selected node-null task.",
    )
    p_nodescan.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config after TOML/CLI merging and exit.",
    )
    p_nodescan.add_argument("--prep-npz", default=None)
    node_group = p_nodescan.add_mutually_exclusive_group(required=False)
    node_group.add_argument("--gene-tree-glob", default=None)
    node_group.add_argument("--gene-tree-list", default=None)
    p_nodescan.add_argument("--species-tree", default=None)
    p_nodescan.add_argument("--out-prefix", default=None)
    p_nodescan.add_argument("--node-null-perms", type=int, default=None)
    p_nodescan.add_argument("--min-clade-size", type=int, default=None)
    p_nodescan.add_argument("--min-out-size", type=int, default=None)
    p_nodescan.add_argument("--min-total-positives", type=int, default=None)
    p_nodescan.add_argument(
        "--node-prefilter-topk",
        type=int,
        default=None,
        help="Keep only the top-K nodes by cheap raw phenotype split score before full fits; 0 disables.",
    )
    p_nodescan.add_argument(
        "--node-prefilter-min-abs-score",
        type=float,
        default=None,
        help="Drop nodes below this cheap raw absolute split score before full fits.",
    )
    p_nodescan.add_argument(
        "--node-screen-backend", choices=["jax-ridge", "none"], default=None
    )
    p_nodescan.add_argument("--node-screen-topk", type=int, default=None)
    p_nodescan.add_argument("--node-screen-ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--node-screen-irls-steps", type=int, default=None)
    p_nodescan.add_argument(
        "--node-screen-pad-nodes",
        type=int,
        default=None,
        help="Pad node-screen columns to this count; 0 uses next power of two.",
    )
    p_nodescan.add_argument("--node-prune-similarity", type=float, default=None)
    p_nodescan.add_argument("--clade-blocks", type=int, default=None)
    p_nodescan.add_argument("--ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--focal-ridge-lambda", type=float, default=None)
    p_nodescan.add_argument("--neff-threshold", type=float, default=None)
    p_nodescan.add_argument("--rho-blend", type=float, default=None)
    p_nodescan.add_argument("--pad-length", type=int, default=None)
    p_nodescan.add_argument(
        "--node-solver-backend",
        choices=["auto", "exact_pql", "pc_ridge", "ridge"],
        default=None,
        help="Backend for exact node membership fits; defaults to auto.",
    )
    p_nodescan.add_argument(
        "--node-use-firth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply Firth bias correction to Bernoulli node fits.",
    )
    p_nodescan.add_argument("--node-pql-iterations", type=int, default=None)
    p_nodescan.add_argument("--node-solver-maxiter", type=int, default=None)
    p_nodescan.add_argument("--node-max-pql-dim", type=int, default=None)
    p_nodescan.add_argument("--seed", type=int, default=None)
    p_nodescan.add_argument(
        "--run-stepwise", action=argparse.BooleanOptionalAction, default=None
    )
    p_nodescan.add_argument("--stepwise-alpha", type=float, default=None)
    p_nodescan.add_argument("--max-origins", type=int, default=None)
    p_nodescan.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes across orthogroups.",
    )
    p_nodescan.add_argument(
        "--worker-threads",
        type=int,
        default=None,
        help="CPU/JAX thread budget per node-scan worker process.",
    )
    p_nodescan.add_argument(
        "--node-null-task",
        choices=["full", "fit", "fit-nulls", "apply"],
        default=None,
    )
    p_nodescan.add_argument("--node-null-shard-index", type=int, default=None)
    p_nodescan.add_argument("--node-null-n-shards", type=int, default=None)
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
    p_seq.add_argument("--config", default=None)
    p_seq.add_argument(
        "--write-config-template",
        default=None,
        help="Write a starter TOML/YAML config and exit. TOML is recommended.",
    )
    p_seq.add_argument(
        "--orthofinder-results",
        default=None,
        help="OrthoFinder Results_* directory; per-OG tree and sequence paths are discovered automatically.",
    )
    p_seq.add_argument(
        "--outdir",
        default=None,
        help="Output directory; fills standard audit, targets, and stem-clade CSV names.",
    )
    p_seq.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config after TOML/CLI merging and exit.",
    )
    p_seq.add_argument("--prep-npz", default=None)
    seq_group = p_seq.add_mutually_exclusive_group(required=False)
    seq_group.add_argument("--gene-tree-glob", default=None)
    seq_group.add_argument("--gene-tree-list", default=None)
    p_seq.add_argument(
        "--species-tree",
        default=None,
        help="Species tree Newick used to normalize terminal gene-tree branch lengths.",
    )
    p_seq.add_argument(
        "--orthogroup-sequences-dir",
        default=None,
        help="Directory of OrthoFinder-style per-OG protein FASTA files.",
    )
    p_seq.add_argument("--out-csv", default=None)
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
    p_seq.add_argument(
        "--count-matrix-cache",
        default=None,
        help="Optional MatrixStore cache for raw count matrix row lookup.",
    )
    p_seq.add_argument("--count-matrix-sep", default=None)
    p_seq.add_argument("--matrix-read-batch-size", type=int, default=None)
    p_seq.add_argument("--min-prevalence", type=float, default=None)
    p_seq.add_argument("--length-sd-frac", type=float, default=None)
    p_seq.add_argument("--rer-epsilon", type=float, default=None)
    p_seq.add_argument(
        "--relaxed-max-copy",
        type=int,
        default=None,
        help="Allow near-single-copy OGs with at most this many collapsed genes per species; set to 1 for strict single-copy mode.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-species",
        type=int,
        default=None,
        help="Maximum number of species allowed to exceed one collapsed gene.",
    )
    p_seq.add_argument(
        "--relaxed-max-multicopy-fraction",
        type=float,
        default=None,
        help="Alternative fraction-based allowance for species exceeding one collapsed gene.",
    )
    copy_prefilter_group = p_seq.add_mutually_exclusive_group()
    copy_prefilter_group.add_argument(
        "--disable-count-copy-prefilter",
        action="store_true",
        default=None,
        help="Do not reject by raw count matrix copy number before parsing trees; useful when raw counts include isoforms/transcripts.",
    )
    copy_prefilter_group.add_argument(
        "--enable-count-copy-prefilter",
        action="store_false",
        dest="disable_count_copy_prefilter",
        help="Use the raw count matrix as a hard copy-number prefilter before parsing trees.",
    )
    p_seq.add_argument(
        "--strict-single-copy",
        action="store_true",
        help="Shortcut for strict 1:1 orthology: max copy 1, no multi-copy species, and raw count prefilter enabled when a count matrix is provided.",
    )
    p_seq.add_argument("--stem-min-clade-size", type=int, default=None)
    p_seq.add_argument("--stem-min-out-size", type=int, default=None)
    p_seq.add_argument("--stem-min-positive-count", type=int, default=None)
    p_seq.add_argument("--stem-min-positive-fraction", type=float, default=None)
    p_seq.add_argument(
        "--stem-null-perms",
        type=int,
        default=None,
        help="Optional unrestricted label-shuffle permutations for stem RER max-statistic p-values.",
    )
    p_seq.add_argument("--stem-seed", type=int, default=None)
    p_seq.add_argument("--prime-fdr-alpha", type=float, default=None)
    p_seq.add_argument("--weak-fdr-alpha", type=float, default=None)
    p_seq.set_defaults(func=cmd_flag_sequence_targets)

    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
