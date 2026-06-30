"""Solver-permutation state assembly for calibration."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.calibrate_io import file_sha256
from orthoglmm.calibrate_solver_metadata import (
    attach_solver_raw_p_metadata,
    build_solver_bin_metadata,
    select_representatives_by_bin,
    select_solver_null_orthogroups,
    select_solver_null_orthogroups_from_meta,
)
from orthoglmm.calibrate_solver_nulls import (
    generate_solver_null_batch,
    generate_solver_response_permutation_indices,
    is_response_null_scheme,
    resolve_solver_null_binning,
    resolve_solver_null_scheme,
)
from orthoglmm.calibrate_state import (
    load_solver_null_pool_plan,
    load_solver_null_pool_plan_payload,
    solver_compatibility_payload,
    solver_settings_payload,
)
from orthoglmm.nulls import estimate_pagels_lambda
from orthoglmm.permutation import derive_clade_blocks
from orthoglmm.provenance import hash_jsonable


FeatureMatrixPathsFn = Callable[[argparse.Namespace], tuple[object, object]]
MetadataStreamFn = Callable[..., tuple[dict[str, dict], dict[str, object], list[dict]]]
LoadPredictorMapFn = Callable[..., dict[str, object]]


def build_solver_state(
    df: pd.DataFrame,
    prep: dict,
    args: argparse.Namespace,
    *,
    include_nulls: bool,
    feature_matrix_paths_for_args: FeatureMatrixPathsFn,
    stream_feature_solver_metadata: MetadataStreamFn,
    stream_count_solver_metadata: MetadataStreamFn,
    load_predictor_map: LoadPredictorMapFn,
) -> dict:
    species_list = _require_species_list(prep)
    candidate_ids = set(df["orthogroup_id"].astype(str))
    feature_matrix, _feature_metadata = feature_matrix_paths_for_args(args)
    stream_feature_selection = bool(feature_matrix)
    stream_count_selection = _uses_count_stream(args)

    phenotype = np.asarray(prep["phenotype"], float)
    lam_hat, _ = estimate_pagels_lambda(phenotype, np.asarray(prep["phylo_cov"], float))
    resolved_scheme = resolve_solver_null_scheme(args.solver_null_scheme, phenotype)
    resolved_binning = resolve_solver_null_binning(
        args.solver_null_binning, resolved_scheme
    )
    clade_blocks = _derive_optional_clade_blocks(
        args=args, species_list=species_list, resolved_scheme=resolved_scheme
    )
    pool_plan = _solver_pool_plan_fields(args)
    null_fields = _solver_null_fields(
        prep=prep,
        args=args,
        species_list=species_list,
        include_nulls=include_nulls,
        resolved_scheme=resolved_scheme,
        lam_hat=float(lam_hat),
        clade_blocks=clade_blocks,
        seed_offset=int(pool_plan["solver_null_pool_plan_seed_offset"]),
    )

    state: dict[str, object] = {
        "species_list": species_list,
        "predictor_map": {},
        "candidate_ids": candidate_ids,
        "lam_hat": float(lam_hat),
        "resolved_scheme": resolved_scheme,
        "resolved_binning": resolved_binning,
        "pad_length": (
            args.pad_length if args.pad_length > 0 else int(len(prep["phenotype"]))
        ),
        "args": args,
        **pool_plan,
        **null_fields,
    }
    if resolved_binning == "global":
        _populate_global_solver_state(
            state=state,
            args=args,
            species_list=species_list,
            candidate_ids=candidate_ids,
            stream_feature_selection=stream_feature_selection,
            stream_count_selection=stream_count_selection,
            stream_feature_solver_metadata=stream_feature_solver_metadata,
            stream_count_solver_metadata=stream_count_solver_metadata,
            load_predictor_map=load_predictor_map,
        )
    elif resolved_binning in {"matched", "hybrid"}:
        _populate_binned_solver_state(
            state=state,
            df=df,
            args=args,
            species_list=species_list,
            candidate_ids=candidate_ids,
            stream_feature_selection=stream_feature_selection,
            stream_count_selection=stream_count_selection,
            stream_feature_solver_metadata=stream_feature_solver_metadata,
            stream_count_solver_metadata=stream_count_solver_metadata,
            load_predictor_map=load_predictor_map,
        )
    else:
        raise ValueError(f"Unsupported solver null binning mode: {resolved_binning}")

    _attach_solver_state_hashes(
        state=state,
        args=args,
        clade_blocks=clade_blocks,
        resolved_scheme=resolved_scheme,
        resolved_binning=resolved_binning,
    )
    state["clade_blocks"] = clade_blocks
    return state


def _require_species_list(prep: dict) -> object:
    species_list = prep.get("species_list")
    if not species_list:
        raise ValueError(
            "prep NPZ must include species_list for solver-permutation calibration"
        )
    return species_list


def _uses_count_stream(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "count_matrix", None) or getattr(args, "matrix_cache", None))


def _derive_optional_clade_blocks(
    *,
    args: argparse.Namespace,
    species_list: object,
    resolved_scheme: str,
) -> list[np.ndarray] | None:
    if resolved_scheme not in {"clade", "fixed_trait_clade"}:
        return None
    if not args.species_tree:
        raise ValueError(
            f"--species-tree is required for --solver-null-scheme {resolved_scheme}"
        )
    return derive_clade_blocks(
        args.species_tree, species_list, target_blocks=args.clade_blocks
    )


def _solver_pool_plan_fields(args: argparse.Namespace) -> dict[str, object]:
    pool_plan_path = getattr(args, "solver_null_pool_plan", None)
    pool_plan_payload = load_solver_null_pool_plan_payload(pool_plan_path)
    pool_plan = load_solver_null_pool_plan(pool_plan_path) if pool_plan_path else {}
    seed_offset = int(pool_plan_payload.get("null_seed_offset", 0) or 0)
    return {
        "solver_null_pool_plan": pool_plan,
        "solver_null_pool_plan_hash": (
            file_sha256(Path(pool_plan_path)) if pool_plan_path else None
        ),
        "solver_null_pool_plan_seed_offset": seed_offset,
    }


def _solver_null_fields(
    *,
    prep: dict,
    args: argparse.Namespace,
    species_list: object,
    include_nulls: bool,
    resolved_scheme: str,
    lam_hat: float,
    clade_blocks: list[np.ndarray] | None,
    seed_offset: int,
) -> dict[str, object]:
    if not include_nulls:
        return {"null_phenotypes": None, "null_response_permutation_indices": None}

    rng = np.random.default_rng(int(args.seed) + int(seed_offset))
    if is_response_null_scheme(resolved_scheme):
        return {
            "null_phenotypes": np.repeat(
                np.asarray(prep["phenotype"], float)[None, :],
                int(args.solver_null_perms),
                axis=0,
            ),
            "null_response_permutation_indices": (
                generate_solver_response_permutation_indices(
                    n_species=len(species_list),
                    resolved_scheme=resolved_scheme,
                    n_null=args.solver_null_perms,
                    clade_blocks=clade_blocks,
                    rng=rng,
                )
            ),
        }

    return {
        "null_phenotypes": generate_solver_null_batch(
            prep=prep,
            resolved_scheme=resolved_scheme,
            n_null=args.solver_null_perms,
            lam_hat=lam_hat,
            clade_blocks=clade_blocks,
            rng=rng,
        ),
        "null_response_permutation_indices": None,
    }


def _populate_global_solver_state(
    *,
    state: dict,
    args: argparse.Namespace,
    species_list: object,
    candidate_ids: set[str],
    stream_feature_selection: bool,
    stream_count_selection: bool,
    stream_feature_solver_metadata: MetadataStreamFn,
    stream_count_solver_metadata: MetadataStreamFn,
    load_predictor_map: LoadPredictorMapFn,
) -> None:
    if stream_feature_selection or stream_count_selection:
        _mode_meta, _bin_payload, global_meta = _stream_solver_metadata(
            args=args,
            species_list=species_list,
            candidate_ids=candidate_ids,
            stream_feature_selection=stream_feature_selection,
            stream_feature_solver_metadata=stream_feature_solver_metadata,
            stream_count_solver_metadata=stream_count_solver_metadata,
        )
        selected_ogs = select_solver_null_orthogroups_from_meta(
            global_meta, args.solver_null_ogs, args.seed
        )
        predictor_map = load_predictor_map(args, species_list, selected_ogs)
    else:
        predictor_map = load_predictor_map(args, species_list)
        selected_ogs = select_solver_null_orthogroups(
            predictor_map,
            candidate_ids,
            args.solver_null_ogs,
            args.seed,
        )
    if not selected_ogs:
        raise ValueError("Solver-permutation calibration did not select any orthogroups")
    state["selected_ogs"] = selected_ogs
    state["predictor_map"] = predictor_map


def _populate_binned_solver_state(
    *,
    state: dict,
    df: pd.DataFrame,
    args: argparse.Namespace,
    species_list: object,
    candidate_ids: set[str],
    stream_feature_selection: bool,
    stream_count_selection: bool,
    stream_feature_solver_metadata: MetadataStreamFn,
    stream_count_solver_metadata: MetadataStreamFn,
    load_predictor_map: LoadPredictorMapFn,
) -> None:
    predictor_map: dict[str, object] = {}
    if stream_feature_selection or stream_count_selection:
        mode_meta, bin_payload, _global_meta = _stream_solver_metadata(
            args=args,
            species_list=species_list,
            candidate_ids=candidate_ids,
            stream_feature_selection=stream_feature_selection,
            stream_feature_solver_metadata=stream_feature_solver_metadata,
            stream_count_solver_metadata=stream_count_solver_metadata,
        )
    else:
        predictor_map = load_predictor_map(args, species_list)
        mode_meta, bin_payload = build_solver_bin_metadata(
            predictor_map,
            candidate_ids,
            presence_bins=args.solver_presence_bins,
            copy_bins=args.solver_copy_bins,
            args=args,
        )

    attach_solver_raw_p_metadata(mode_meta, df)
    selected_by_mode = _select_binned_representatives(mode_meta, args)
    if not any(selected_by_mode[mode] for mode in selected_by_mode):
        raise ValueError(
            "Matched solver-permutation calibration did not select any representative orthogroups"
        )
    if stream_feature_selection or stream_count_selection:
        predictor_map = load_predictor_map(
            args, species_list, _selected_binned_orthogroup_ids(selected_by_mode)
        )
    state["mode_meta"] = mode_meta
    state["bin_payload"] = bin_payload
    state["selected_by_mode"] = selected_by_mode
    state["predictor_map"] = predictor_map


def _stream_solver_metadata(
    *,
    args: argparse.Namespace,
    species_list: object,
    candidate_ids: set[str],
    stream_feature_selection: bool,
    stream_feature_solver_metadata: MetadataStreamFn,
    stream_count_solver_metadata: MetadataStreamFn,
) -> tuple[dict[str, dict], dict[str, object], list[dict]]:
    stream_fn = (
        stream_feature_solver_metadata
        if stream_feature_selection
        else stream_count_solver_metadata
    )
    return stream_fn(
        args,
        species_list,
        candidate_ids,
        presence_bins=args.solver_presence_bins,
        copy_bins=args.solver_copy_bins,
    )


def _select_binned_representatives(
    mode_meta: dict[str, dict[str, dict]], args: argparse.Namespace
) -> dict[str, dict[str, list[str]]]:
    selected_by_mode: dict[str, dict[str, list[str]]] = {}
    for mode_offset, (mode_name, meta_by_id) in enumerate(sorted(mode_meta.items())):
        selected_by_mode[mode_name] = select_representatives_by_bin(
            meta_by_id,
            n_select=args.solver_null_ogs,
            reps_per_bin=args.solver_reps_per_bin,
            seed=args.seed + mode_offset,
            min_raw_p=args.solver_representative_min_raw_p,
        )
    return selected_by_mode


def _selected_binned_orthogroup_ids(
    selected_by_mode: dict[str, dict[str, list[str]]]
) -> set[str]:
    return {
        og_id
        for by_bin in selected_by_mode.values()
        for ogs in by_bin.values()
        for og_id in ogs
    }


def _attach_solver_state_hashes(
    *,
    state: dict,
    args: argparse.Namespace,
    clade_blocks: list[np.ndarray] | None,
    resolved_scheme: str,
    resolved_binning: str,
) -> None:
    settings_payload = solver_settings_payload(
        args=args,
        state=state,
        predictor_map=state["predictor_map"],
        clade_blocks=clade_blocks,
        resolved_scheme=resolved_scheme,
        resolved_binning=resolved_binning,
    )
    state["settings_payload"] = settings_payload
    state["settings_hash"] = hash_jsonable(settings_payload)
    state["compatibility_payload"] = solver_compatibility_payload(settings_payload)
    state["compatibility_hash"] = hash_jsonable(state["compatibility_payload"])
