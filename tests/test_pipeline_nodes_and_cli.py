import json

import jax.numpy as jnp
import numpy as np

from orthoglmm import cli_calibrate, cli_filter_verify, pipeline_nodes


def test_node_worker_eval_reports_uninitialized_worker():
    pipeline_nodes._NODE_WORKER_CTX = None

    out = pipeline_nodes._node_worker_eval(
        node_id=1,
        mask_bool=np.array([True, False]),
        init_locs=None,
        posterior_samples=4,
    )

    assert out == {"ok": False, "error": "worker not initialized"}


def test_node_worker_eval_summarizes_fake_svi_output(monkeypatch):
    calls = {}

    def fake_run_svi(model, y, clade, L, mvn_jitter, **kwargs):
        calls["model"] = model
        calls["y"] = np.asarray(y)
        calls["clade"] = np.asarray(clade)
        calls["posterior_samples"] = kwargs["posterior_samples"]
        posterior = {
            "beta_gene": jnp.array([-1.0, 0.0, 1.0, 2.0], dtype=float),
            "phylo_var": jnp.array([0.2, 0.4], dtype=float),
        }
        return posterior, -3.0, {"final_loss": -3.0, "stalled": False}

    monkeypatch.setattr(pipeline_nodes, "run_svi", fake_run_svi)
    pipeline_nodes._node_worker_init(
        y_arr=np.array([0, 1, 1], dtype=float),
        L_arr=np.eye(3),
        mvn_jitter_val=1e-6,
        step_size=0.01,
        svi_steps=10,
        svi_min_steps=2,
        svi_early_stop=True,
        svi_window=5,
        svi_tol=1e-3,
        grad_clip=10.0,
        threads=1,
        base_seed=123,
    )

    out = pipeline_nodes._node_worker_eval(
        node_id=7,
        mask_bool=np.array([True, False, True]),
        init_locs={"beta_gene": 0.0},
        posterior_samples=4,
    )

    assert out["ok"] is True
    np.testing.assert_allclose(out["beta_mean"], 0.5, rtol=0, atol=1e-12)
    assert out["beta_ci"][0] < out["beta_ci"][1]
    assert out["or_ci"][0] < out["or_ci"][1]
    np.testing.assert_allclose(out["phylo_var_mean"], 0.3, rtol=0, atol=1e-7)
    assert out["conv"]["stalled"] is False
    np.testing.assert_array_equal(calls["clade"], np.array([1, 0, 1]))


def test_cli_calibrate_writes_json_from_null_builder(tmp_path, monkeypatch, capsys):
    out_path = tmp_path / "calibrator.json"

    def fake_builder(paths):
        assert [p.name for p in paths] == ["nulls"]
        return {"presence": {"z": [0.0], "p": [1.0]}}

    monkeypatch.setattr(cli_calibrate, "build_calibrator_from_null_dirs", fake_builder)

    status = cli_calibrate.main([str(tmp_path / "nulls"), "--out", str(out_path)])

    assert status == 0
    assert json.loads(out_path.read_text()) == {"presence": {"z": [0.0], "p": [1.0]}}
    assert "Wrote calibrator" in capsys.readouterr().out


def test_cli_filter_verify_delegates_to_verify_main(monkeypatch):
    calls = {}

    class DummyParser:
        def parse_args(self, argv):
            calls["argv"] = argv
            return {"parsed": True}

    def fake_run_verify(args):
        calls["args"] = args
        return 0

    monkeypatch.setattr(cli_filter_verify, "build_parser", lambda: DummyParser())
    monkeypatch.setattr(cli_filter_verify, "_run_verify", fake_run_verify)

    status = cli_filter_verify.main(["--input", "x"])

    assert status == 0
    assert calls["argv"] == ["--input", "x"]
    assert calls["args"] == {"parsed": True}
