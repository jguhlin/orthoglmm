"""Tests for the lightweight Laplace benchmark helper."""

from __future__ import annotations

import importlib

import numpy as np
import pytest


bench = importlib.import_module("scripts.bench_laplace")


def test_make_psd_and_gen_data_shapes_are_valid() -> None:
    np.random.seed(3)
    cov = bench.make_psd(5, jitter=1e-2)

    assert cov.shape == (5, 5)
    np.testing.assert_allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)

    cfg = bench.BenchConfig(n=6, family="poisson")
    x_pheno, y, gen_cov = bench.gen_data(cfg)
    assert x_pheno.shape == (6,)
    assert y.shape == (6,)
    assert gen_cov.shape == (6, 6)
    assert np.all(y >= 0)

    with pytest.raises(ValueError, match="family must be"):
        bench.gen_data(bench.BenchConfig(n=4, family="gaussian"))


def test_run_once_and_benchmark_use_solver_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_solver(x_pheno, y, cov, **kwargs):
        calls.append((x_pheno.shape, y.shape, cov.shape, kwargs))
        return {"z_beta": float(len(calls))}

    monkeypatch.setattr(bench, "solve_glmm_robust", fake_solver)
    monkeypatch.setattr(bench, "_IMPORT_ERROR", None)

    cfg = bench.BenchConfig(
        n=4,
        reps=3,
        family="bernoulli",
        ridge_lambda=0.1,
        rho_blend=0.2,
        neff_threshold=7.0,
    )
    result = bench.run_once(cfg)
    assert result == {"z_beta": 1.0}
    assert calls[-1][0] == (4,)
    assert calls[-1][1] == (4,)
    assert calls[-1][2] == (4, 4)
    kwargs = calls[-1][3]
    assert kwargs["family"] == "bernoulli"
    assert kwargs["ridge_lambda"] == 0.1
    assert kwargs["rho_blend"] == 0.2
    assert kwargs["neff_threshold"] == 7.0
    assert kwargs["options"].pql_iterations == 3
    assert kwargs["options"].maxiter == 1000
    assert kwargs["options"].firth_policy == "always"

    stats = bench.benchmark(cfg)
    assert stats["n"] == 4
    assert stats["family"] == "bernoulli"
    assert stats["reps"] == 3
    assert stats["pql_iterations"] == 3
    assert stats["solver_maxiter"] == 1000
    assert stats["firth_policy"] == "always"
    assert stats["per_run_sec"] >= 0.0
    assert stats["median_z"] == 4.0
    assert len(calls) == 5  # one direct run, one warmup, three benchmark reps


def test_benchmark_reports_import_error_when_solver_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bench, "solve_glmm_robust", None)
    monkeypatch.setattr(bench, "_IMPORT_ERROR", RuntimeError("no jax"))

    with pytest.raises(RuntimeError, match="JAX solver unavailable"):
        bench.benchmark(bench.BenchConfig(n=4, reps=1))


def test_main_prints_benchmark_summary(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(
        bench,
        "benchmark",
        lambda cfg: {
            "n": cfg.n,
            "family": cfg.family,
            "reps": cfg.reps,
            "ridge_lambda": cfg.ridge_lambda,
            "rho_blend": cfg.rho_blend,
            "seconds": 0.25,
            "per_run_sec": 0.125,
            "median_z": 1.5,
        },
    )

    assert bench.main(["--n", "5", "--reps", "2", "--family", "poisson"]) == 0
    out = capsys.readouterr().out
    assert "n=5 family=poisson reps=2" in out
    assert "0.1250s/run" in out
    assert "median z=1.500" in out
