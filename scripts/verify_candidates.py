"""Phase 3: Verification heuristics for top orthogroup candidates.

This script is intentionally conservative: if required inputs are missing or a
heuristic cannot be computed, the corresponding column is filled with ``NA`` so
the pipeline can still progress.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import json

import numpy as np
import pandas as pd
import dendropy

try:
    from ete3 import Tree  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Tree = None  # sentinel so we can raise a friendlier error later

from orthoglmm.nulls import apply_isotonic_calibrator
from orthoglmm.predictors import generate_predictors_from_tree

# Dating functionality (optional)
try:
    from orthoglmm.dating import (
        calculate_node_ages,
        find_trait_origin_node,
        reconstruct_ancestral_states,
    )

    DATING_AVAILABLE = True
except ImportError:
    DATING_AVAILABLE = False


def rank_verified_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Rank candidates with stable tie-breaking at calibrated p-value floors."""
    out = df.copy()
    if "p_val_calibrated" in out.columns:
        out["_rank_p_calibrated"] = pd.to_numeric(
            out["p_val_calibrated"], errors="coerce"
        )
        z_values = (
            out["z_score"]
            if "z_score" in out.columns
            else pd.Series(np.nan, index=out.index)
        )
        out["_rank_abs_z"] = pd.to_numeric(z_values, errors="coerce").abs()
        out = out.sort_values(
            ["_rank_p_calibrated", "_rank_abs_z", "orthogroup_id"],
            ascending=[True, False, True],
            na_position="last",
        )
        return out.drop(columns=["_rank_p_calibrated", "_rank_abs_z"]).reset_index(
            drop=True
        )
    if "z_score" in out.columns:
        return out.sort_values(
            "z_score", ascending=False, key=lambda s: np.abs(s)
        ).reset_index(drop=True)
    return out.reset_index(drop=True)


def _load_tree(path: str) -> "Tree":
    if Tree is None:
        raise RuntimeError("ete3 is required for convergence counting; install ete3")
    return Tree(path)


def load_trait(
    phenotype_csv: str, value_col: str, species_col: str = "Species"
) -> pd.Series:
    df = pd.read_csv(phenotype_csv, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    if species_col not in df.columns or value_col not in df.columns:
        raise ValueError(
            f"Phenotype file must contain columns {species_col} and {value_col}"
        )

    sr = df.set_index(species_col)[value_col]

    def to_binary_or_nan(x):
        val = str(x).strip().lower()
        pos = {"yes", "eusocial", "1", "1.0", "true"}
        neg = {"no", "solitary", "0", "0.0", "false"}
        missing = {"", "na", "nan", "none", "unknown"}
        if val in pos:
            return 1.0
        if val in neg:
            return 0.0
        if val in missing:
            return np.nan
        try:
            return float(val)
        except Exception:
            return np.nan

    sr_num = sr.apply(to_binary_or_nan)
    return sr_num


def load_genotypes(
    genotype_csv: str,
    species_col: str = "Species",
    og_col: str = "orthogroup_id",
    presence_col: str = "presence",
    copy_col: str = "copy_number",
) -> pd.DataFrame:
    # Allow automatic delimiter inference so tabs/commas both work for wide tables
    df = pd.read_csv(genotype_csv, sep=None, engine="python")
    if og_col not in df.columns:
        if species_col not in df.columns:
            raise ValueError(
                f"Genotype table must have either a {og_col} column or be wide with a {species_col} column"
            )
        wide = df.set_index(species_col)
        melted = wide.reset_index().melt(
            id_vars=species_col, var_name=og_col, value_name="value"
        )
        melted[presence_col] = (melted["value"] > 0).astype(int)
        melted[copy_col] = melted["value"]
        return melted
    # ensure presence/copy columns exist
    if presence_col not in df.columns:
        if copy_col in df.columns:
            df[presence_col] = (
                pd.to_numeric(df[copy_col], errors="coerce").fillna(0) > 0
            )
        else:
            df[presence_col] = 1
    if copy_col not in df.columns:
        df[copy_col] = df[presence_col]
    return df


def build_lookup_from_gene_trees(
    og_ids, gene_tree_dir: str, species_list_file: str, presence_col: str, copy_col: str
):
    species_list = [
        sp.strip()
        for sp in Path(species_list_file).read_text().splitlines()
        if sp.strip()
    ]
    presence_lookup = {}
    copy_lookup = {}
    for og in og_ids:
        tree_path = Path(gene_tree_dir) / f"{og}_tree.txt"
        if not tree_path.exists():
            continue
        try:
            t = dendropy.Tree.get(
                path=str(tree_path), schema="newick", preserve_underscores=True
            )
            x_presence, x_copynumber = generate_predictors_from_tree(t, species_list)
            presence_lookup[og] = pd.Series(
                x_presence.astype(int), index=species_list, name=presence_col
            )
            copy_lookup[og] = pd.Series(
                x_copynumber.astype(int), index=species_list, name=copy_col
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping gene tree for {og} at {tree_path}: {exc}",
                RuntimeWarning,
            )
            continue
    return presence_lookup, copy_lookup


def build_lookup_from_genotypes(
    geno: pd.DataFrame,
    *,
    og_col: str,
    species_col: str,
    presence_col: str,
    copy_col: str,
) -> tuple[dict, dict]:
    """Build presence/copy lookup dictionaries from a long genotype table."""

    presence_lookup = {}
    copy_lookup = {}
    for og, sub in geno.groupby(og_col):
        sub_idx = sub.set_index(species_col)
        presence_lookup[og] = sub_idx[presence_col]
        copy_lookup[og] = sub_idx[copy_col]
    return presence_lookup, copy_lookup


def load_optional_calibrator(path: str | None) -> dict | None:
    """Load a calibrator JSON if a path is provided and exists."""

    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return None


def parse_target_branches(value: str | None) -> list[str]:
    """Parse comma-separated target branch labels."""

    if not value:
        return []
    return [t.strip() for t in value.split(",") if t.strip()]


def _align_vectors(trait_map: pd.Series, gene_map: pd.Series):
    common = trait_map.index.intersection(gene_map.index)
    if common.empty:
        return None, None, []
    t = trait_map.loc[common].astype(float).to_numpy()
    g = gene_map.loc[common].astype(float).to_numpy()
    return t, g, list(common)


def calculate_specificity(trait_vec: np.ndarray, gene_vec: np.ndarray) -> float:
    if trait_vec is None or gene_vec is None or trait_vec.size == 0:
        return np.nan
    tn = np.sum((trait_vec == 0) & (gene_vec == 0))
    fp = np.sum((trait_vec == 0) & (gene_vec == 1))
    denom = tn + fp
    if denom == 0:
        return np.nan
    return float(tn / denom)


def _ete_fitch_child_sets(children, attr_name: str) -> set:
    child_sets = [getattr(child, attr_name) for child in children]
    inter = set.intersection(*child_sets)
    return inter if inter else set.union(*child_sets)


def _assign_ete_fitch_sets(tree, phenotype_map: dict, gene_map: dict) -> None:
    for node in tree.traverse("postorder"):
        if node.is_leaf():
            node.p_set = {phenotype_map.get(node.name, 0)}
            node.g_set = {gene_map.get(node.name, 0)}
            continue
        node.p_set = _ete_fitch_child_sets(node.children, "p_set")
        node.g_set = _ete_fitch_child_sets(node.children, "g_set")


def _single_state(state_set: set):
    return list(state_set)[0]


def _is_matching_transition(node) -> bool:
    p_curr = _single_state(node.p_set)
    p_parent = _single_state(node.up.p_set)
    g_curr = _single_state(node.g_set)
    g_parent = _single_state(node.up.g_set)
    return (p_curr != p_parent) and (g_curr != g_parent) and (p_curr == g_curr)


def count_convergence(tree_newick: str, phenotype_map: dict, gene_map: dict) -> int:
    if Tree is None:
        warnings.warn("ete3 not installed; convergence count skipped", RuntimeWarning)
        return np.nan
    t = _load_tree(tree_newick)
    _assign_ete_fitch_sets(t, phenotype_map, gene_map)
    events = 0
    for node in t.traverse("preorder"):
        if node.is_root():
            continue
        if _is_matching_transition(node):
            events += 1
    return int(events)


def calculate_dosage_z_score(copy_vec: np.ndarray, trait_vec: np.ndarray) -> float:
    if copy_vec is None or trait_vec is None or copy_vec.size == 0:
        return np.nan
    high_cn = (copy_vec > 2).astype(int)
    if np.sum(high_cn) < 5:
        return np.nan
    # simple z = correlation scaled
    centered = high_cn - high_cn.mean()
    t_center = trait_vec - trait_vec.mean()
    denom = np.sqrt(np.sum(centered**2) * np.sum(t_center**2))
    if denom == 0:
        return np.nan
    r = np.sum(centered * t_center) / denom
    return float(r * np.sqrt(len(high_cn)))


def calculate_loco_stability(
    tree_newick: str, trait_map: pd.Series, gene_map: pd.Series, min_clade_size: int = 5
) -> float:
    if Tree is None:
        return np.nan
    t = _load_tree(tree_newick)
    base_t, base_g, _ = _align_vectors(trait_map, gene_map)
    if base_t is None:
        return np.nan
    # baseline sign
    base_r = _safe_corr(base_t, base_g)
    keep = 0
    total = 0
    for tt, gg in _root_child_leaveout_vectors(t, trait_map, gene_map, min_clade_size):
        r = _safe_corr(tt, gg)
        if np.isnan(r) or np.isnan(base_r):
            continue
        total += 1
        if np.sign(r) == np.sign(base_r):
            keep += 1
    if total == 0:
        return np.nan
    return float(keep / total)


def calculate_bridge_impact(
    z_weighted: float | None, z_unweighted: float | None
) -> float:
    if z_weighted is None or z_unweighted is None:
        return np.nan
    if not (np.isfinite(z_weighted) and np.isfinite(z_unweighted)):
        return np.nan
    return float(abs(float(z_weighted) - float(z_unweighted)))


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    return np.corrcoef(x, y)[0, 1] if x.size > 2 else np.nan


def _root_child_leaveout_vectors(
    tree,
    trait_map: pd.Series,
    gene_map: pd.Series,
    min_clade_size: int,
):
    for child in tree.get_children():
        leaves = [lf.name for lf in child.iter_leaves()]
        if len(leaves) < min_clade_size:
            continue
        mask_trait = trait_map.drop(index=leaves, errors="ignore")
        mask_gene = gene_map.drop(index=leaves, errors="ignore")
        tt, gg, _ = _align_vectors(mask_trait, mask_gene)
        if tt is not None and tt.size >= 4:
            yield tt, gg


def _fitch_states(tree, state_map: dict):
    """Assign Fitch parsimony sets for a binary state map; returns sets per node name."""
    for node in tree.postorder_node_iter():
        if node.is_leaf():
            node.state_set = {int(state_map.get(node.taxon.label, 0))}
        else:
            child_sets = [c.state_set for c in node.child_node_iter()]
            inter = set.intersection(*child_sets)
            node.state_set = inter if inter else set.union(*child_sets)
    return tree


def _collect_gains(tree):
    gains = set()
    for node in tree.preorder_node_iter():
        if hasattr(node, "is_root") and callable(node.is_root):
            is_root = node.is_root()
        else:
            is_root = node.parent_node is None
        if is_root:
            continue
        curr = list(node.state_set)[0]
        parent = list(node.parent_node.state_set)[0]
        if parent == 0 and curr == 1:
            gains.add(
                node.taxon.label
                if node.is_leaf()
                else node.label or getattr(node, "taxon", None) or str(id(node))
            )
    return gains


def _node_ancestor_labels(node) -> set[str]:
    ancestors = set()
    while node.parent_node is not None:
        node = node.parent_node
        if node.taxon:
            ancestors.add(node.taxon.label)
        elif node.label:
            ancestors.add(node.label)
    return ancestors


def _node_descendant_labels(node) -> set[str]:
    return {leaf.taxon.label for leaf in node.leaf_iter() if leaf.taxon}


def _temporal_class_for_node(
    node, target_name: str, gene_gains: set
) -> tuple[float, str]:
    name_set = {node.taxon.label} if node.taxon else {target_name}
    if gene_gains & name_set:
        return 1.0, "Synchronous"
    if _node_ancestor_labels(node) & gene_gains:
        return 0.75, "Pre-adaptation"
    if _node_descendant_labels(node) & gene_gains:
        return 0.5, "Consolidation"
    return 0.0, "Clade-Linked"


def evaluate_temporal_concordance(
    tree_newick: str, trait_map: dict, gene_map: dict, target_branches: list[str]
):
    if not target_branches:
        return np.nan, "NA"
    t = dendropy.Tree.get(
        path=str(tree_newick), schema="newick", preserve_underscores=True
    )
    _fitch_states(t, trait_map)
    trait_gains = _collect_gains(t)
    _fitch_states(t, gene_map)
    gene_gains = _collect_gains(t)

    best_score = 0.0
    best_class = "Clade-Linked"
    for tgt_name in target_branches:
        node = t.find_node_with_label(tgt_name) or t.find_node_with_taxon_label(
            tgt_name
        )
        if node is None:
            continue
        score, cls = _temporal_class_for_node(node, tgt_name, gene_gains)
        if score > best_score:
            best_score, best_class = score, cls
    if best_score == 0.0 and best_class == "Clade-Linked":
        return np.nan, best_class
    return best_score, best_class


def compute_rf_importance(
    trait_vec: pd.Series, presence_lookup: dict, og_list: list[str]
):
    try:
        from xgboost import XGBClassifier
    except Exception:
        return None
    if trait_vec.empty:
        return None
    species = trait_vec.index
    mat = []
    valid_ogs = []
    for og in og_list:
        ser = presence_lookup.get(og)
        if ser is None:
            continue
        ser = ser.reindex(species).fillna(0)
        mat.append(ser.to_numpy())
        valid_ogs.append(og)
    if not mat:
        return None
    X = np.vstack(mat).T  # species x genes
    y = trait_vec.to_numpy().astype(int)
    if X.shape[0] < 5 or X.shape[1] < 2:
        return None
    model = XGBClassifier(
        max_depth=3,
        n_estimators=200,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="logloss",
        n_jobs=1,
    )
    model.fit(X, y)
    importance = model.get_booster().get_score(importance_type="gain")
    scores = {og: importance.get(f"f{i}", 0.0) for i, og in enumerate(valid_ogs)}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    rank_map = {og: i + 1 for i, (og, _) in enumerate(ranked)}
    return rank_map


def assign_modules(
    top_hits: pd.DataFrame, presence_lookup: dict, species_col: str = "Species"
) -> pd.Series:
    # Minimal Jaccard clustering: genes with identical presence vectors share an id.
    signatures = {}
    module_ids = []
    next_id = 1
    og_values = (
        top_hits["parent_orthogroup_id"]
        if "parent_orthogroup_id" in top_hits.columns
        else top_hits["orthogroup_id"]
    )
    for og in og_values:
        vec = tuple(presence_lookup.get(og, []))
        if vec in signatures:
            module_ids.append(signatures[vec])
        else:
            signatures[vec] = next_id
            module_ids.append(next_id)
            next_id += 1
    return pd.Series(module_ids, index=top_hits.index, name="module_id")


def _extract_calibrator_for_mode(cal_obj: dict | None, mode: str | None) -> dict | None:
    """Return the calibrator entry (z/p arrays) matching a given test_mode."""

    if cal_obj is None or not isinstance(cal_obj, dict):
        return None

    def _resolve(candidate: object) -> dict | None:
        if not isinstance(candidate, dict):
            return None
        if {"z", "p"}.issubset(candidate.keys()):
            return candidate
        entry = candidate.get(mode) if mode else None
        if isinstance(entry, dict):
            return entry
        return None

    for key in ("mode_calibrators", "calibrators", "calibrator"):
        entry = _resolve(cal_obj.get(key))
        if entry is not None:
            return entry
    return _resolve(cal_obj)


def lambda_quantile_from_calibrator(
    z_score: float, calibrator_obj: dict | None, test_mode: str | None
) -> float:
    """Map a z-score through the mode-specific empirical calibrator."""

    cal_entry = _extract_calibrator_for_mode(calibrator_obj, test_mode)
    if cal_entry is None or not cal_entry.get("z") or not cal_entry.get("p"):
        return np.nan
    values = apply_isotonic_calibrator(np.asarray([z_score], dtype=float), cal_entry)
    return float(values[0])


def row_orthogroup(row, fallback_col: str = "OG") -> str | None:
    """Return the orthogroup identifier from a pandas itertuples row."""

    if hasattr(row, "orthogroup_id"):
        return getattr(row, "orthogroup_id")
    return getattr(row, fallback_col, None)


def row_lookup_orthogroup(row, fallback_col: str = "OG") -> str | None:
    """Return the parent OG used for genotype/gene-tree lookups."""

    parent = getattr(row, "parent_orthogroup_id", None)
    if parent is not None and pd.notna(parent) and str(parent).strip():
        return str(parent)
    return row_orthogroup(row, fallback_col)


def is_presence_like_mode(test_mode: str | None) -> bool:
    mode = str(test_mode or "")
    return mode == "presence_absence" or mode.endswith("_presence")


def is_count_like_mode(test_mode: str | None) -> bool:
    mode = str(test_mode or "")
    return mode == "copy_number" or mode.endswith("_count")


def is_content_feature_mode(test_mode: str | None) -> bool:
    return is_presence_like_mode(test_mode) or is_count_like_mode(test_mode)


def _presence_based_metrics(
    *,
    test_mode: str,
    trait: pd.Series,
    tree_path: str,
    gene_presence: pd.Series | None,
    target_branches: list[str],
) -> tuple[float, float, float, float, str]:
    spec_val = np.nan
    conv_val = np.nan
    loco_val = np.nan
    temp_score = np.nan
    temp_class = "NA"
    if gene_presence is None:
        return spec_val, conv_val, loco_val, temp_score, temp_class

    t_vec, g_vec, _ = _align_vectors(trait, gene_presence)
    if t_vec is None:
        return spec_val, conv_val, loco_val, temp_score, temp_class

    content_mode = is_content_feature_mode(test_mode)
    if content_mode:
        spec_val = calculate_specificity(t_vec, g_vec)
        conv_val = count_convergence(
            tree_path, trait.to_dict(), gene_presence.to_dict()
        )
    loco_val = calculate_loco_stability(tree_path, trait, gene_presence)
    if target_branches and content_mode:
        temp_score, temp_class = evaluate_temporal_concordance(
            tree_path,
            trait.to_dict(),
            gene_presence.to_dict(),
            target_branches,
        )
    return spec_val, conv_val, loco_val, temp_score, temp_class


def _dosage_metric(
    *, test_mode: str, trait: pd.Series, gene_copy: pd.Series | None
) -> float:
    if gene_copy is None or not is_presence_like_mode(test_mode):
        return np.nan
    t_vec, c_vec, _ = _align_vectors(trait, gene_copy)
    return calculate_dosage_z_score(c_vec, t_vec)


def _lambda_quantile_metric(
    *,
    row,
    og: str | None,
    test_mode: str,
    calibrator_obj: dict | None,
) -> float:
    if calibrator_obj is None:
        return np.nan
    try:
        return lambda_quantile_from_calibrator(
            getattr(row, "z_score", np.nan), calibrator_obj, test_mode
        )
    except Exception as exc:
        warnings.warn(
            f"Failed to apply calibrator for {og} ({test_mode}): {exc}",
            RuntimeWarning,
        )
        return np.nan


def _bridge_impact_metric(row) -> float:
    if not (hasattr(row, "z_score_weighted") and hasattr(row, "z_score_unweighted")):
        return np.nan
    return calculate_bridge_impact(
        getattr(row, "z_score_weighted"), getattr(row, "z_score_unweighted")
    )


def calculate_candidate_metrics(
    *,
    row,
    og: str | None,
    test_mode: str,
    trait: pd.Series,
    tree_path: str,
    gene_presence: pd.Series | None,
    gene_copy: pd.Series | None,
    calibrator_obj: dict | None,
    target_branches: list[str],
) -> dict:
    """Calculate verification metrics for one candidate row."""

    spec_val, conv_val, loco_val, temp_score, temp_class = _presence_based_metrics(
        test_mode=test_mode,
        trait=trait,
        tree_path=tree_path,
        gene_presence=gene_presence,
        target_branches=target_branches,
    )
    dosage_val = _dosage_metric(test_mode=test_mode, trait=trait, gene_copy=gene_copy)
    lambda_quant = _lambda_quantile_metric(
        row=row, og=og, test_mode=test_mode, calibrator_obj=calibrator_obj
    )
    bridge_impact = _bridge_impact_metric(row)

    return {
        "n_independent_events": conv_val,
        "specificity": spec_val,
        "bridge_weight_impact": bridge_impact,
        "loco_stability": loco_val,
        "lambda_null_quantile": lambda_quant,
        "dosage_z_score": dosage_val,
        "temporal_concordance": temp_score,
        "event_classification": temp_class,
    }


def load_candidate_lookups(
    args: argparse.Namespace, hits: pd.DataFrame
) -> tuple[dict, dict]:
    """Load candidate presence/copy lookups from genotype data or gene trees."""

    if args.genotypes:
        geno = load_genotypes(
            args.genotypes,
            species_col=args.species_column,
            og_col=args.og_column,
            presence_col=args.presence_column,
            copy_col=args.copy_column,
        )
        presence_lookup, copy_lookup = build_lookup_from_genotypes(
            geno,
            og_col=args.og_column,
            species_col=args.species_column,
            presence_col=args.presence_column,
            copy_col=args.copy_column,
        )
        return presence_lookup, copy_lookup

    og_ids = hits[args.og_column].unique()
    return build_lookup_from_gene_trees(
        og_ids,
        args.gene_tree_dir,
        args.species_list,
        args.presence_column,
        args.copy_column,
    )


def load_dating_calibrations(path: str | None) -> dict | None:
    """Load dating calibrations from JSON or first-two-column CSV."""

    if not path or not Path(path).exists():
        return None
    with open(path, "r") as f:
        if path.endswith(".json"):
            return json.load(f)
        cal_df = pd.read_csv(path)
    return dict(zip(cal_df.iloc[:, 0], cal_df.iloc[:, 1]))


def calculate_dating_summary(
    args: argparse.Namespace, tree_path: str, trait: pd.Series
) -> dict:
    """Calculate optional trait-origin dating metadata."""

    if getattr(args, "calculate_dating", False) and DATING_AVAILABLE:
        print("Calculating dating information...")
        try:
            calibrations = load_dating_calibrations(getattr(args, "calibrations", None))
            node_ages = calculate_node_ages(
                tree_path, calibration_dict=calibrations, method="sum"
            )
            trait_map = trait.to_dict()
            origin_node, origin_age, species_set = find_trait_origin_node(
                tree_path, trait_map, node_ages=node_ages, method="fitch"
            )

            dating_data = {
                "trait_origin_node": origin_node,
                "trait_origin_age": origin_age,
                "trait_origin_age_unit": "MYA" if calibrations else "relative",
                "species_in_origin_clade": sorted(species_set),
            }

            print(f"  Trait origin node: {origin_node}")
            print(
                f"  Trait origin age: {origin_age:.2f} {'MYA' if calibrations else 'relative units'}"
            )

        except Exception as e:
            warnings.warn(f"Failed to calculate dating: {e}")
            return {}
    else:
        dating_data = {}
    return dating_data


def build_verified_candidates_df(
    *,
    hits: pd.DataFrame,
    args: argparse.Namespace,
    trait: pd.Series,
    tree_path: str,
    presence_lookup: dict,
    copy_lookup: dict,
    calibrator_obj: dict | None,
    target_branches: list[str],
    rf_rank_map: dict | None,
    dating_data: dict,
) -> pd.DataFrame:
    """Build the ranked verification output table without writing it."""

    out_rows = []
    for row in hits.itertuples(index=False):
        og = row_orthogroup(row, args.og_column)
        lookup_og = row_lookup_orthogroup(row, args.og_column)
        test_mode = getattr(row, "test_mode", "presence_absence")
        gene_presence = presence_lookup.get(lookup_og)
        gene_copy = copy_lookup.get(lookup_og)

        rec = row._asdict() if hasattr(row, "_asdict") else dict(row)
        rec.setdefault("lookup_orthogroup_id", lookup_og)
        rec.update(
            calculate_candidate_metrics(
                row=row,
                og=og,
                test_mode=test_mode,
                trait=trait,
                tree_path=tree_path,
                gene_presence=gene_presence,
                gene_copy=gene_copy,
                calibrator_obj=calibrator_obj,
                target_branches=target_branches,
            )
        )
        rec.update(
            {
                "rf_importance_rank": (
                    rf_rank_map.get(lookup_og) if rf_rank_map else np.nan
                ),
                "trait_origin_node": dating_data.get("trait_origin_node"),
                "trait_origin_age": dating_data.get("trait_origin_age"),
                "trait_origin_age_unit": dating_data.get("trait_origin_age_unit"),
                "species_in_origin_clade": ",".join(
                    dating_data.get("species_in_origin_clade", [])
                ),
            }
        )
        out_rows.append(rec)

    out_df = pd.DataFrame(out_rows)
    out_df = rank_verified_candidates(out_df)
    out_df.insert(0, "rank", np.arange(1, len(out_df) + 1))
    try:
        out_df["module_id"] = assign_modules(hits, presence_lookup)
    except Exception as exc:
        warnings.warn(f"Failed to assign candidate modules: {exc}", RuntimeWarning)
        out_df["module_id"] = np.nan
    return out_df


def prepare_verified_candidates(args: argparse.Namespace) -> pd.DataFrame:
    """Load inputs and build the ranked candidate verification table."""
    hits = pd.read_csv(args.top_hits)
    tree_path = args.tree
    trait = load_trait(args.phenotype, args.phenotype_column, args.species_column)

    presence_lookup, copy_lookup = load_candidate_lookups(args, hits)
    calibrator_obj = load_optional_calibrator(args.calibrator)
    target_branches = parse_target_branches(args.target_branches)
    rf_ogs = (
        hits["parent_orthogroup_id"].dropna().astype(str).unique().tolist()
        if "parent_orthogroup_id" in hits.columns
        else list(hits[args.og_column].unique())
    )
    rf_rank_map = compute_rf_importance(trait, presence_lookup, rf_ogs)
    dating_data = calculate_dating_summary(args, tree_path, trait)
    return build_verified_candidates_df(
        hits=hits,
        args=args,
        trait=trait,
        tree_path=tree_path,
        presence_lookup=presence_lookup,
        copy_lookup=copy_lookup,
        calibrator_obj=calibrator_obj,
        target_branches=target_branches,
        rf_rank_map=rf_rank_map,
        dating_data=dating_data,
    )


def write_verified_candidates(out_df: pd.DataFrame, output: str | Path) -> Path:
    """Write verified candidates to CSV and return the output path."""
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_path


def main(args: argparse.Namespace) -> None:
    out_df = prepare_verified_candidates(args)
    out_path = write_verified_candidates(out_df, args.out)
    print(f"wrote {len(out_df)} rows to {out_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify top orthogroup candidates with phylogenetic heuristics"
    )
    p.add_argument("--top-hits", required=True, dest="top_hits")
    p.add_argument("--tree", required=True, help="Species tree in Newick format")
    p.add_argument(
        "--genotypes",
        required=False,
        default=None,
        help="Optional long or wide genotype table; if omitted, presence/copy are parsed from gene trees",
    )
    p.add_argument(
        "--phenotype",
        required=True,
        help="Phenotype table with Species and a binary column",
    )
    p.add_argument("--phenotype-column", default="phenotype")
    p.add_argument("--species-column", default="Species")
    p.add_argument("--og-column", default="orthogroup_id")
    p.add_argument("--presence-column", default="presence")
    p.add_argument("--copy-column", default="copy_number")
    p.add_argument(
        "--gene-tree-dir",
        default=".",
        help="Directory containing <OG>_tree.txt files (used when --genotypes not supplied)",
    )
    p.add_argument(
        "--species-list",
        default="species_names.txt",
        help="Species list for tree-derived predictors",
    )
    p.add_argument(
        "--calibrator",
        default=None,
        help="Calibrator JSON from calibration stage for lambda quantile",
    )
    p.add_argument(
        "--target-branches",
        default=None,
        help="Comma-separated list of target branch labels for temporal concordance",
    )
    p.add_argument(
        "--calculate-dating",
        action="store_true",
        help="Calculate trait origin dating information (adds columns: trait_origin_node, trait_origin_age, etc.)",
    )
    p.add_argument(
        "--calibrations",
        default=None,
        help="Fossil calibrations for absolute dating (JSON or CSV with node->age mapping in MYA)",
    )
    p.add_argument("--out", default="top_candidates_rich.csv")
    return p


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main(build_parser().parse_args())
