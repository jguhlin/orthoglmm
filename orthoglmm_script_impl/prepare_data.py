"""Prepare trait-level inputs for the filter+verify pipeline.

Outputs a small NPZ bundle with phenotype vector, phylogenetic covariance,
covariates (GC/BUSCO/etc.), bridge weights, and metadata for downstream stages.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import ArpackError

from orthoglmm.pipeline_io import prepare_trait_inputs
from orthoglmm.nulls import estimate_pagels_lambda
from orthoglmm.provenance import write_provenance
from orthoglmm.solver_utils import calculate_neff_from_cov


def _prepare_inputs(args: argparse.Namespace) -> dict:
    return prepare_trait_inputs(
        args.species_list,
        args.cov_matrix,
        args.phenotype_file,
        args.phenotype_column,
        drop_missing_phenotypes=not args.keep_missing,
        busco_column=args.busco_column,
        covariate_columns=args.covariate_columns,
        bridge_scale=args.bridge_scale,
        bridge_r2_disable=args.bridge_r2_disable,
        bridge_mode="off" if args.large_n_mode else args.bridge_mode,
    )


def _lambda_and_neff(prep: dict, large_n_mode: bool):
    if large_n_mode:
        return float("nan"), {"status": "skipped_large_n"}, float("nan")
    lam_hat, lam_res = estimate_pagels_lambda(prep["phenotype"], prep["phylo_cov"])
    return lam_hat, lam_res, calculate_neff_from_cov(prep["phylo_cov"])


def _dense_pc_covariates(phylo_cov: np.ndarray, pc_k: int) -> np.ndarray:
    w, v = np.linalg.eigh(phylo_cov)
    order = np.argsort(w)[::-1]
    return v[:, order[:pc_k]]


def _large_n_pc_covariates(phylo_cov: np.ndarray, pc_k: int) -> np.ndarray:
    from scipy.sparse.linalg import eigsh

    k = min(int(pc_k), max(1, phylo_cov.shape[0] - 2))
    _w, v = eigsh(phylo_cov, k=k, which="LA")
    return v


def _pc_covariates(prep: dict, args: argparse.Namespace) -> np.ndarray | None:
    if args.pc_k <= 0:
        return None
    if args.large_n_mode:
        return _large_n_pc_covariates(prep["phylo_cov"], args.pc_k)
    return _dense_pc_covariates(prep["phylo_cov"], args.pc_k)


def _optional_pc_covariates(prep: dict, args: argparse.Namespace) -> np.ndarray | None:
    try:
        return _pc_covariates(prep, args)
    except (np.linalg.LinAlgError, ArpackError) as exc:
        solver = "eigsh" if args.large_n_mode else "eigh"
        warnings.warn(
            f"Trait {args.phenotype_column!r}: could not compute {args.pc_k} "
            f"requested phylogenetic PCs with {solver}: {exc}. "
            "Continuing without phylogenetic PC covariates.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _write_prep_bundle(
    prep: dict, out_prefix: str, pc_cov: np.ndarray | None, n_eff: float
) -> Path:
    out_npz = Path(out_prefix + ".npz")
    np.savez(
        out_npz,
        species_list=np.array(prep["species_list"], dtype=str),
        phylo_cov=prep["phylo_cov"],
        phenotype=prep["phenotype"],
        busco=prep["busco"] if prep["busco"] is not None else np.array([]),
        covariates=(
            prep["covariates"]
            if prep["covariates"] is not None
            else np.empty((len(prep["phenotype"]), 0))
        ),
        bridge_weights=prep["bridge_weights"],
        pc_covariates=(
            pc_cov if pc_cov is not None else np.empty((len(prep["phenotype"]), 0))
        ),
        n_eff=np.array([n_eff], dtype=float),
    )
    return out_npz


def _prepare_meta(args: argparse.Namespace, prep: dict, lam_hat: float, lam_res, n_eff):
    return {
        "phenotype_column": args.phenotype_column,
        "covariate_columns": prep["covariate_names"],
        "busco_column": args.busco_column,
        "lambda_hat": float(lam_hat),
        "lambda_opt": lam_res.x if hasattr(lam_res, "x") else None,
        "lambda_success": bool(getattr(lam_res, "success", False)),
        "n_eff": n_eff,
        "pc_k": args.pc_k,
    }


def _write_meta(out_prefix: str, meta: dict) -> Path:
    out_meta = Path(out_prefix + "_meta.json")
    out_meta.write_text(json.dumps(meta, indent=2))
    return out_meta


def _write_prepare_provenance(
    args: argparse.Namespace, out_npz: Path, out_meta: Path, meta: dict
) -> None:
    out_prov = Path(args.out_prefix + "_provenance.json")
    write_provenance(
        out_prov,
        repo_root=Path(__file__).resolve().parents[1],
        argv=sys.argv,
        inputs=[args.species_list, args.cov_matrix, args.phenotype_file],
        outputs=[out_npz, out_meta],
        extra={"stage": "prepare_data", "meta": meta},
    )


def main(args: argparse.Namespace) -> None:
    prep = _prepare_inputs(args)
    lam_hat, lam_res, n_eff = _lambda_and_neff(prep, args.large_n_mode)
    pc_cov = _optional_pc_covariates(prep, args)
    out_npz = _write_prep_bundle(prep, args.out_prefix, pc_cov, n_eff)
    meta = _prepare_meta(args, prep, lam_hat, lam_res, n_eff)
    out_meta = _write_meta(args.out_prefix, meta)
    _write_prepare_provenance(args, out_npz, out_meta, meta)
    print(f"Wrote {out_npz} and {out_meta}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare trait data and weights")
    p.add_argument("--species-list", required=True)
    p.add_argument("--cov-matrix", required=True)
    p.add_argument("--phenotype-file", required=True)
    p.add_argument("--phenotype-column", required=True)
    p.add_argument(
        "--covariate-columns",
        nargs="*",
        default=None,
        help="Additional covariate columns from phenotype file (e.g., GC BUSCO)",
    )
    p.add_argument(
        "--busco-column",
        default=None,
        help="Column name for BUSCO completeness in phenotype table (optional)",
    )
    p.add_argument(
        "--keep-missing",
        action="store_true",
        help="Do not drop taxa with missing phenotype annotations",
    )
    p.add_argument("--bridge-scale", type=float, default=5.0)
    p.add_argument("--bridge-r2-disable", type=float, default=0.95)
    p.add_argument(
        "--bridge-mode",
        choices=["dense", "off"],
        default="dense",
        help="Bridge-weight mode; dense preserves current behavior, off writes unit weights",
    )
    p.add_argument(
        "--large-n-mode",
        action="store_true",
        help="Skip dense lambda/n_eff/bridge prep and use sparse PC extraction",
    )
    p.add_argument(
        "--pc-k",
        type=int,
        default=5,
        help="Number of phylogenetic PCs to precompute for PC ridge fallback",
    )
    p.add_argument("--out-prefix", default="prep")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
