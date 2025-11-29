"""Calibrate genome-wide stats using lambda-matched nulls and isotonic regression."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import jax
from scipy import stats as sps

from orthoglmm.nulls import (
    estimate_pagels_lambda,
    simulate_lambda_nulls,
    apply_isotonic_calibrator,
    isotonic_decreasing_fit,
)
from orthoglmm.permutation import derive_clade_blocks


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = np.empty_like(p)
    ranked[order] = np.minimum.accumulate((p[order] * n) / (np.arange(n) + 1))[::-1][::-1]
    ranked = np.minimum(ranked, 1.0)
    return ranked


def _generate_chunk(entry: dict, ctx: dict) -> np.ndarray:
    mode = entry["mode"]
    sims = entry["size"]
    n_species = ctx["n_species"]
    if mode == "pagel":
        return np.asarray(
            simulate_lambda_nulls(entry["jax_key"], sims, ctx["phylo_cov"], ctx["lam_hat"])
        ).reshape(-1)
    rng = np.random.default_rng(entry["np_seed"])
    if mode == "iid":
        return rng.standard_normal(n_species * sims)
    if mode == "clade":
        block_map = ctx.get("block_map")
        if block_map is None:
            raise ValueError("Clade null mode requested but no species tree blocks were provided")
        block_vals = rng.standard_normal((ctx["n_blocks"], sims))
        chunk = block_vals[block_map]
        noise = ctx.get("clade_noise", 0.0)
        if noise > 0:
            chunk += rng.standard_normal(chunk.shape) * noise
        return chunk.reshape(-1)
    raise ValueError(f"Unsupported null mode: {mode}")


def _build_plan(mode_sequence: list[str], total_draws: int, batch: int, seed: int) -> tuple[list[dict], dict[str, int]]:
    base = total_draws // len(mode_sequence)
    rem = total_draws % len(mode_sequence)
    entry_targets: list[tuple[str, int]] = []
    for idx, mode in enumerate(mode_sequence):
        alloc = base + (1 if idx < rem else 0)
        if alloc > 0:
            entry_targets.append((mode, alloc))
    if not entry_targets:
        raise ValueError("Number of null draws must be at least the number of mix components")

    mode_counts: dict[str, int] = {}
    for mode, alloc in entry_targets:
        mode_counts[mode] = mode_counts.get(mode, 0) + alloc

    current_key = jax.random.PRNGKey(seed)
    np_seed = int(seed)
    plan: list[dict] = []
    batch = max(1, batch)
    for mode, alloc in entry_targets:
        remaining = alloc
        while remaining > 0:
            sims = min(batch, remaining)
            entry = {"mode": mode, "size": sims}
            if mode == "pagel":
                current_key, subkey = jax.random.split(current_key)
                entry["jax_key"] = subkey
            else:
                entry["np_seed"] = np_seed
                np_seed += 1
            plan.append(entry)
            remaining -= sims
    return plan, mode_counts


def _compute_null_stats(plan: list[dict], ctx: dict) -> dict:
    stats = {}
    for entry in plan:
        mode = entry["mode"]
        chunk = _generate_chunk(entry, ctx)
        info = stats.setdefault(mode, {"sum": 0.0, "sum_sq": 0.0, "count": 0})
        info["sum"] += float(chunk.sum())
        info["sum_sq"] += float(np.dot(chunk, chunk))
        info["count"] += chunk.size
    for info in stats.values():
        cnt = max(info["count"], 1)
        mean = info["sum"] / cnt
        var = max(info["sum_sq"] / cnt - mean**2, 1e-12)
        info["mean"] = mean
        info["std"] = math.sqrt(var)
    return stats


def main(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.genome_wide)
    if "test_mode" not in df.columns:
        if "test" in df.columns:
            df["test_mode"] = df["test"]
        else:
            df["test_mode"] = "presence_absence"

    prep_npz = np.load(args.prep_npz, allow_pickle=True)
    pheno = prep_npz["phenotype"]
    phylo_cov = prep_npz["phylo_cov"]
    n_eff = float(np.asarray(prep_npz["n_eff"]).item())
    species_list = None
    if "species_list" in prep_npz.files:
        species_list = [str(x) for x in prep_npz["species_list"].tolist()]

    allowed_modes = {"pagel", "iid", "clade"}

    def _norm_mode(name: str) -> str:
        return name.strip().lower()

    if args.null_mode == "mix":
        if not args.null_mix:
            raise ValueError("--null-mix must be provided when --null-mode=mix")
        mode_sequence = [_norm_mode(m) for m in args.null_mix.split(",") if m.strip()]
    else:
        mode_sequence = [_norm_mode(args.null_mode)]
    if not mode_sequence:
        raise ValueError("At least one null mode must be specified")
    for mode in mode_sequence:
        if mode not in allowed_modes:
            raise ValueError(f"Unsupported null mode '{mode}'. Choose from {sorted(allowed_modes)}")

    needs_clade = "clade" in mode_sequence
    block_map = None
    n_blocks = 0
    if needs_clade:
        if species_list is None or not species_list:
            raise ValueError("prep NPZ must include species_list when using clade null mode")
        if not args.species_tree:
            raise ValueError("--species-tree is required when using clade null mode")
        blocks = derive_clade_blocks(args.species_tree, species_list, target_blocks=args.clade_blocks)
        block_map = np.full(len(species_list), -1, dtype=int)
        for idx, blk in enumerate(blocks):
            for sp_idx in blk:
                block_map[sp_idx] = idx
        if np.any(block_map < 0):
            missing = np.where(block_map < 0)[0]
            for sp_idx in missing:
                block_map[sp_idx] = int(block_map.max() + 1)
        n_blocks = int(block_map.max() + 1) if block_map.size else 0

    lam_hat, _ = estimate_pagels_lambda(pheno, phylo_cov)

    ctx = {
        "phylo_cov": phylo_cov,
        "lam_hat": lam_hat,
        "n_species": len(pheno),
        "block_map": block_map,
        "n_blocks": n_blocks,
        "clade_noise": max(0.0, args.clade_noise),
    }

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        pa = pq = None  # type: ignore

    parquet_enabled = (not args.skip_null_parquet) and (pa is not None and pq is not None)

    df["p_val_calibrated"] = np.nan
    mode_payload: dict[str, dict] = {}
    lambda_raw_map: dict[str, float] = {}
    lambda_cal_map: dict[str, float] = {}
    parquet_map: dict[str, str | None] = {}

    guard_neff = 25.0
    guard_sd_hi = 2.0

    grouped = list(df.groupby("test_mode"))
    if not grouped:
        raise ValueError("No test_mode column found in genome-wide stats")

    for offset, (mode_name, sub) in enumerate(grouped):
        obs_z = sub["z_score"].to_numpy(dtype=float)
        if obs_z.size == 0:
            continue

        plan_seed = args.seed + offset
        plan, mode_counts = _build_plan(mode_sequence, args.n_null, args.null_batch_size, plan_seed)
        mode_stats = _compute_null_stats(plan, ctx)
        pool_size = len(pheno) * args.n_null

        obs_sd = float(np.std(obs_z))
        reasons = []
        if n_eff < guard_neff:
            reasons.append("low_neff")
        if obs_sd > guard_sd_hi:
            reasons.append("inflated_sd")
        guard_scale = obs_sd if reasons else 1.0
        guard_info = {
            "enabled": bool(reasons),
            "reasons": reasons,
            "scale_factor": guard_scale,
        }

        pq_writer = None
        pq_path = None
        if parquet_enabled:
            pq_path = Path(f"{args.out_prefix}_{mode_name}_null_chunks.parquet")
            if pq_path.exists():
                pq_path.unlink()
            pq_writer = pq.ParquetWriter(str(pq_path), pa.schema([("chunk", pa.int32()), ("z", pa.float32())]))

        gt = np.zeros(obs_z.size, dtype=np.int64)
        eq = np.zeros(obs_z.size, dtype=np.int64)
        abs_obs = np.abs(obs_z)

        chunk_counter = 0
        for entry in plan:
            chunk = _generate_chunk(entry, ctx)
            stats = mode_stats[entry["mode"]]
            chunk_norm = (chunk - stats["mean"]) / stats["std"]
            chunk_scaled = chunk_norm * guard_scale

            if pq_writer is not None:
                chunk_col = np.full(chunk_scaled.size, chunk_counter, dtype=np.int32)
                table = pa.Table.from_pydict({"chunk": chunk_col, "z": chunk_scaled.astype(np.float32)})
                pq_writer.write_table(table)

            abs_norm = np.abs(chunk_scaled)
            abs_norm.sort()
            m = abs_norm.size
            thresh = abs_obs
            hi = np.searchsorted(abs_norm, thresh, side="right")
            lo = np.searchsorted(abs_norm, thresh, side="left")
            gt += m - hi
            eq += hi - lo
            chunk_counter += 1

        if pq_writer is not None:
            pq_writer.close()

        mid = (1.0 + gt + 0.5 * eq) / (1.0 + pool_size)
        payload: dict[str, object]
        try:
            z_grid, p_grid = isotonic_decreasing_fit(obs_z, mid)
            p_cal = apply_isotonic_calibrator(obs_z, {"z": z_grid, "p": p_grid})
            payload = {
                "mode": "isotonic",
                "obs_sd": obs_sd,
                "guard": guard_info,
                "z": z_grid.tolist(),
                "p": p_grid.tolist(),
            }
        except Exception:
            p_cal = mid
            payload = {
                "mode": "empirical",
                "obs_sd": obs_sd,
                "guard": guard_info,
                "z": [],
                "p": [],
            }

        df.loc[sub.index, "p_val_calibrated"] = p_cal
        lambda_gc = float(np.median(obs_z ** 2) / 0.455)
        payload["lambda_gc"] = lambda_gc
        payload["lambda_gc_raw"] = lambda_gc
        p_clipped = np.clip(p_cal, 1e-300, 1.0)
        try:
            chi_vals = sps.chi2.isf(p_clipped, 1)
            lambda_gc_cal = float(np.nanmedian(chi_vals) / 0.455)
        except Exception:
            lambda_gc_cal = float("nan")
        payload["lambda_gc_calibrated"] = lambda_gc_cal
        lambda_raw_map[mode_name] = lambda_gc
        lambda_cal_map[mode_name] = lambda_gc_cal
        if pq_path is not None:
            payload["null_chunks_parquet"] = str(pq_path)
            parquet_map[mode_name] = str(pq_path)
        else:
            parquet_map[mode_name] = None
        payload["null_mode_counts"] = mode_counts
        payload["pool_size"] = pool_size
        mode_payload[mode_name] = payload

    if "wald_p" in df.columns:
        df["p_value_raw"] = df["wald_p"]
    elif "p_value" in df.columns:
        df["p_value_raw"] = df["p_value"]
    else:
        df["p_value_raw"] = np.nan
    df["p_value_calibrated"] = df["p_val_calibrated"]
    df["lambda_gc_raw"] = df["test_mode"].map(lambda_raw_map)
    df["lambda_gc_calibrated"] = df["test_mode"].map(lambda_cal_map)

    df["fdr"] = bh_fdr(df["p_val_calibrated"].to_numpy())

    top = df.nsmallest(args.top_n, "p_val_calibrated")

    out_gw = Path(args.out_prefix + "_genome_wide_stats.csv")
    out_top = Path(args.out_prefix + "_top_candidates.csv")
    out_cal = Path(args.out_prefix + "_calibrator.json")
    df.to_csv(out_gw, index=False)
    top.to_csv(out_top, index=False)

    cal_payload = {
        "stat": "z_beta",
        "lambda_hat": lam_hat,
        "n_null": args.n_null,
        "n_eff": n_eff,
        "null_batch_size": args.null_batch_size,
        "null_modes": mode_sequence,
        "modes": mode_payload,
    }
    alias_map = {
        "presence": "presence",
        "presence_absence": "presence",
        "copy": "copynumber",
        "copynumber": "copynumber",
        "copy_number": "copynumber",
    }
    for key, payload in mode_payload.items():
        alias = alias_map.get(key)
        if alias:
            cal_payload[alias] = payload

    out_cal.write_text(json.dumps(cal_payload, indent=2))
    np.save(
        args.out_prefix + "_null_z.npy",
        {
            "n_null": args.n_null,
            "n_species": len(pheno),
            "batch_size": args.null_batch_size,
            "null_modes": mode_sequence,
            "parquet": parquet_map,
        },
    )
    print(f"Wrote {out_gw} and {out_top}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate ridge outputs with lambda nulls")
    p.add_argument("--genome-wide", required=True)
    p.add_argument("--prep-npz", required=True)
    p.add_argument("--n-null", type=int, default=200000, help="Number of Pagel-λ null phenotypes to draw (shared across test modes)")
    p.add_argument("--top-n", type=int, default=2000, help="Number of rows to keep in the top-candidates CSV (full genome-wide CSV always emitted)")
    p.add_argument("--null-batch-size", type=int, default=10000, help="Number of phenotypes to simulate per batch when streaming null draws")
    p.add_argument("--skip-null-parquet", action="store_true", help="Disable writing streamed normalized null chunks to Parquet")
    p.add_argument("--null-mode", choices=["pagel", "iid", "clade", "mix"], default="pagel", help="Null draw strategy; mix lets you specify multiple modes via --null-mix")
    p.add_argument("--null-mix", default=None, help="Comma-separated list of null modes when --null-mode=mix (e.g., pagel,iid,clade)")
    p.add_argument("--species-tree", default=None, help="Species tree (Newick) required for clade null mode")
    p.add_argument("--clade-blocks", type=int, default=16, help="Target number of monophyletic blocks for clade null mode")
    p.add_argument("--clade-noise", type=float, default=0.1, help="Extra iid noise added to clade null draws")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-prefix", default="calibrated")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
