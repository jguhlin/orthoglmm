"""Lightweight speed benchmark for the deterministic ridge/Laplace solver.

Generates synthetic phylogenetic covariance and responses, then times repeated
calls to `solve_glmm_robust`. Intended as a quick sanity/perf check; results are
informational, not scientific.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # pragma: no cover - optional dependency
    from orthoglmm.solver_types import SolverOptions
    from orthoglmm.solver_robust import solve_glmm_robust
except Exception as exc:  # pragma: no cover
    SolverOptions = None
    solve_glmm_robust = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass
class BenchConfig:
    n: int = 200
    reps: int = 10
    family: str = "bernoulli"  # or "poisson"
    ridge_lambda: float = 0.25
    rho_blend: float = 0.0
    neff_threshold: float = 15.0
    pql_iterations: int = 3
    solver_maxiter: int = 1000
    firth_policy: str = "always"
    firth_max_iter: int = 25
    firth_tol: float = 1e-5


def make_psd(n: int, jitter: float = 1e-3) -> np.ndarray:
    a = np.random.randn(n, n)
    cov = a @ a.T / n
    cov.flat[:: n + 1] += jitter  # add jitter on the diagonal
    return cov


def gen_data(cfg: BenchConfig):
    cov = make_psd(cfg.n)
    x_pheno = np.random.randn(cfg.n)
    if cfg.family == "bernoulli":
        y = np.random.binomial(1, 0.5, size=cfg.n)
    elif cfg.family == "poisson":
        y = np.random.poisson(1.0, size=cfg.n)
    else:
        raise ValueError("family must be bernoulli or poisson")
    return x_pheno, y, cov


def run_once(cfg: BenchConfig):
    x_pheno, y, cov = gen_data(cfg)
    options = SolverOptions(
        pql_iterations=cfg.pql_iterations,
        maxiter=cfg.solver_maxiter,
        firth_policy=cfg.firth_policy,
        use_firth=cfg.firth_policy != "never",
        firth_max_iter=cfg.firth_max_iter,
        firth_tol=cfg.firth_tol,
    )
    return solve_glmm_robust(
        x_pheno,
        y,
        cov,
        family=cfg.family,
        ridge_lambda=cfg.ridge_lambda,
        rho_blend=cfg.rho_blend,
        neff_threshold=cfg.neff_threshold,
        options=options,
    )


def benchmark(cfg: BenchConfig):
    if solve_glmm_robust is None:
        raise RuntimeError(
            "JAX solver unavailable: " f"{_IMPORT_ERROR!r}"
            if _IMPORT_ERROR
            else "Unknown import error"
        )

    # Warmup
    run_once(cfg)

    zs = []
    t0 = time.perf_counter()
    for _ in range(cfg.reps):
        res = run_once(cfg)
        zs.append(res.get("z_beta"))
    elapsed = time.perf_counter() - t0
    return {
        "n": cfg.n,
        "family": cfg.family,
        "reps": cfg.reps,
        "ridge_lambda": cfg.ridge_lambda,
        "rho_blend": cfg.rho_blend,
        "neff_threshold": cfg.neff_threshold,
        "pql_iterations": cfg.pql_iterations,
        "solver_maxiter": cfg.solver_maxiter,
        "firth_policy": cfg.firth_policy,
        "firth_max_iter": cfg.firth_max_iter,
        "firth_tol": cfg.firth_tol,
        "seconds": elapsed,
        "per_run_sec": elapsed / cfg.reps,
        "median_z": float(np.nanmedian(zs)),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark the Laplace/ridge solver")
    p.add_argument("--n", type=int, default=200, help="Number of species/samples")
    p.add_argument("--reps", type=int, default=10, help="Number of solver runs")
    p.add_argument(
        "--family",
        choices=["bernoulli", "poisson"],
        default="bernoulli",
        help="Response family",
    )
    p.add_argument("--ridge-lambda", type=float, default=0.25)
    p.add_argument("--rho-blend", type=float, default=0.0)
    p.add_argument("--neff-threshold", type=float, default=15.0)
    p.add_argument("--pql-iterations", type=int, default=3)
    p.add_argument("--solver-maxiter", type=int, default=1000)
    p.add_argument(
        "--firth-policy",
        choices=["always", "auto", "never"],
        default="always",
    )
    p.add_argument("--firth-max-iter", type=int, default=25)
    p.add_argument("--firth-tol", type=float, default=1e-5)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BenchConfig(
        n=args.n,
        reps=args.reps,
        family=args.family,
        ridge_lambda=args.ridge_lambda,
        rho_blend=args.rho_blend,
        neff_threshold=args.neff_threshold,
        pql_iterations=args.pql_iterations,
        solver_maxiter=args.solver_maxiter,
        firth_policy=args.firth_policy,
        firth_max_iter=args.firth_max_iter,
        firth_tol=args.firth_tol,
    )
    stats = benchmark(cfg)
    print(
        (
            f"n={stats['n']} family={stats['family']} reps={stats['reps']} "
            f"ridge_lambda={stats['ridge_lambda']} rho_blend={stats['rho_blend']} -> "
            f"{stats['per_run_sec']:.4f}s/run (total {stats['seconds']:.2f}s), "
            f"median z={stats['median_z']:.3f}"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
