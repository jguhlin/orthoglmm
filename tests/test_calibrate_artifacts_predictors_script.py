"""Calibration artifact and predictor script tests split from test_calibrate_script."""

import test_calibrate_script as _base

for _name, _value in vars(_base).items():
    if not _name.startswith(("__", "test_")):
        globals()[_name] = _value


def test_calibration_finalization_helpers_write_outputs_and_provenance_lists(
    tmp_path: Path,
):
    args = Namespace(
        out_prefix=str(tmp_path / "cal"),
        top_n=1,
        calibration_backend="parametric",
        trait_name="trait_a",
        rho_blend=0.2,
        auto_rho=False,
        n_null=5,
        null_batch_size=2,
        null_mode="iid",
    )
    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "wald_p": [0.2, 0.01],
            "p_val_calibrated": [0.2, 0.01],
            "z_score": [1.0, 3.0],
        }
    )
    mode_payload = {
        "presence_absence": {"mode": "empirical"},
        "_meta": {"n_null": 5, "null_batch_size": 2, "null_modes": ["iid"]},
        "_parquet": {},
    }

    out_df, top, paths = _MODULE._finalize_calibration_results(
        args=args,
        prep=prep,
        df=df,
        mode_payload=mode_payload,
        lambda_raw_map={"presence_absence": 1.2},
        lambda_cal_map={"presence_absence": 0.8},
        lam_hat=0.1,
    )

    assert out_df["fdr"].tolist() == [0.2, 0.02]
    assert out_df["feature_id"].tolist() == ["OG1", "OG2"]
    assert out_df["feature_type"].tolist() == ["orthogroup", "orthogroup"]
    assert out_df["trait"].tolist() == ["trait_a", "trait_a"]
    assert out_df["model_family"].tolist() == ["bernoulli", "bernoulli"]
    assert out_df["effect"].isna().all()
    assert out_df["direction"].tolist() == ["enriched", "enriched"]
    assert out_df["empirical_p"].tolist() == [0.2, 0.01]
    assert out_df["empirical_q"].tolist() == [0.2, 0.02]
    assert out_df["n_species"].tolist() == [2, 2]
    assert out_df["n_trait_positive"].tolist() == [1, 1]
    assert out_df["n_trait_negative"].tolist() == [1, 1]
    assert out_df["n_null_replicates"].tolist() == [5, 5]
    assert out_df["calibration_mode"].tolist() == ["parametric", "parametric"]
    assert out_df["calibration_status"].tolist() == [
        "diagnostic_only",
        "diagnostic_only",
    ]
    assert out_df["convergence_status"].tolist() == ["unknown", "unknown"]
    assert out_df["signature_member_count"].tolist() == [1, 1]
    assert out_df["dedup_signature"].tolist() == [False, False]
    for col in [
        "settings_hash",
        "tree_hash",
        "trait_hash",
        "covariate_hash",
        "species_mask_hash",
        "feature_matrix_hash",
        "orthoglmm_version",
    ]:
        assert col in out_df.columns
    assert out_df["species_mask_id"].tolist() == out_df["species_mask_hash"].tolist()
    assert out_df["calibration_failed"].tolist() == [False, False]
    assert top["orthogroup_id"].tolist() == ["OG2"]
    assert Path(paths["genome_wide"]).exists()
    assert Path(paths["genome_wide_parquet"]).exists()
    assert Path(paths["top_candidates"]).exists()
    assert Path(paths["top_candidates_parquet"]).exists()
    assert Path(paths["calibrator"]).exists()
    assert Path(paths["null_archive"]).exists()
    parquet_df = pd.read_parquet(paths["genome_wide_parquet"])
    csv_df = pd.read_csv(paths["genome_wide"])
    assert list(parquet_df.columns) == list(csv_df.columns)
    assert len(parquet_df) == len(csv_df)
    np.testing.assert_allclose(
        parquet_df["p_val_calibrated"], csv_df["p_val_calibrated"]
    )
    np.testing.assert_allclose(parquet_df["fdr"], csv_df["fdr"])
    assert (
        _MODULE._calibration_provenance_outputs
        is package_calibration_provenance_outputs
    )
    assert _MODULE._calibration_provenance_outputs(paths) == [
        paths["genome_wide"],
        paths["genome_wide_parquet"],
        paths["top_candidates"],
        paths["top_candidates_parquet"],
        paths["calibrator"],
        paths["null_archive"],
    ]
    out_null = tmp_path / "null_shard.parquet"
    assert (
        _MODULE._solver_fit_provenance_outputs is package_solver_fit_provenance_outputs
    )
    assert _MODULE._solver_fit_provenance_path is package_solver_fit_provenance_path
    assert _MODULE._solver_fit_provenance_outputs(out_null) == [
        out_null,
        str(out_null) + ".json",
    ]


def test_solver_bin_metadata_and_tasks_support_dynamic_feature_modes(tmp_path: Path):
    assert _MODULE._presence_bin_id is package_presence_bin_id
    assert _MODULE._quantile_edges is package_quantile_edges
    assert _MODULE._edge_bin is package_edge_bin
    assert _MODULE._build_solver_bin_metadata is package_build_solver_bin_metadata
    assert (
        _MODULE._feature_matrix_paths_for_args is package_feature_matrix_paths_for_args
    )
    assert _MODULE._feature_metadata_for_args is package_feature_metadata_for_args
    assert _MODULE._mode_responses_for_predictor is package_mode_responses_for_predictor
    assert _MODULE._package_load_predictor_map is package_load_predictor_map
    assert _MODULE._package_iter_predictor_batches is package_iter_predictor_batches
    assert (
        _MODULE._package_stream_feature_solver_metadata
        is package_stream_feature_solver_metadata
    )
    assert (
        _MODULE._package_stream_count_solver_metadata
        is package_stream_count_solver_metadata
    )

    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\nDUP:OG1:1\t1\t0\t2\nXENOLOG_OG:OG2\t0\t1\t1\n"
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP:OG1:1\tduplication_event\tOG1\n"
        "XENOLOG_OG:OG2\txenolog_orthogroup\tOG2\n"
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"])
    mode_meta, bin_payload = _MODULE._build_solver_bin_metadata(
        predictor_map,
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
        args=args,
    )

    assert set(mode_meta) == {
        "duplication_presence",
        "duplication_count",
        "xenolog_presence",
        "xenolog_count",
    }
    assert bin_payload["duplication_presence"]["type"] == "fixed_prevalence"
    assert bin_payload["xenolog_count"]["type"] == "quantile_mean_count_x_zero_fraction"

    state = {
        "predictor_map": predictor_map,
        "null_phenotypes": np.array([[1.0, 0.0, 1.0]]),
        "null_response_permutation_indices": None,
        "resolved_binning": "global",
        "selected_ogs": list(predictor_map),
        "args": args,
    }
    tasks = list(_MODULE._iter_solver_null_tasks(state))

    assert [task["mode"] for task in tasks] == [
        "duplication_presence",
        "duplication_count",
        "xenolog_presence",
        "xenolog_count",
    ]
    assert _MODULE._solver_null_task_count(state) == 4


def test_feature_matrix_predictor_subset_streams_only_requested_ids(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"], {"OG3"})

    assert set(predictor_map) == {"OG3"}
    np.testing.assert_array_equal(predictor_map["OG3"], np.array([3.0, 0.0, 1.0]))
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_feature_matrix_predictor_subset_uses_matrix_cache(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    cache = tmp_path / "features.sparse.cache"
    build_matrix_cache(
        matrix,
        cache,
        ["A", "B", "C"],
        metadata_path=metadata,
        chunksize=1,
        matrix_kind="feature",
        layout="sparse",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=str(cache),
        matrix_read_batch_size=1,
        count_matrix=None,
        count_matrix_sep=None,
        gene_tree_list=None,
        gene_tree_glob=None,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["C", "A"], {"OG3"})

    assert set(predictor_map) == {"OG3"}
    np.testing.assert_array_equal(predictor_map["OG3"], np.array([1.0, 3.0]))
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_stream_feature_solver_metadata_uses_matrix_cache(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "OG1\t1\t0\t0\n" "OG2\t0\t2\t0\n" "OG3\t3\t0\t1\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "OG2\tduplication_event\tP2\n"
        "OG3\txenolog_orthogroup\tP3\n",
        encoding="utf-8",
    )
    cache = tmp_path / "features.sparse.cache"
    build_matrix_cache(
        matrix,
        cache,
        ["A", "B", "C"],
        metadata_path=metadata,
        chunksize=1,
        matrix_kind="feature",
        layout="sparse",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        matrix_cache=str(cache),
        matrix_read_batch_size=1,
        solver_meta=None,
    )

    mode_meta, bin_payload, global_meta = _MODULE._stream_feature_solver_metadata(
        args,
        ["C", "A"],
        {"OG3"},
        presence_bins=2,
        copy_bins=2,
    )

    assert set(mode_meta) == {"xenolog_presence", "xenolog_count"}
    assert mode_meta["xenolog_presence"]["OG3"]["valid_representative"] is False
    assert mode_meta["xenolog_count"]["OG3"]["valid_representative"] is True
    assert bin_payload["xenolog_count"]["type"] == "quantile_mean_count_x_zero_fraction"
    assert global_meta[0]["og_id"] == "OG3"
    assert args._feature_metadata_by_id["OG3"]["feature_type"] == "xenolog_orthogroup"


def test_stream_feature_solver_metadata_matches_eager_bins(tmp_path: Path):
    matrix = tmp_path / "features.tsv"
    matrix.write_text(
        "feature_id\tA\tB\tC\n" "DUP1\t1\t0\t2\n" "XENO1\t0\t1\t1\n" "META1\t2\t2\t0\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "features_meta.tsv"
    metadata.write_text(
        "feature_id\tfeature_type\tparent_orthogroup_id\n"
        "DUP1\tduplication_event\tOG1\n"
        "XENO1\txenolog_orthogroup\tOG2\n"
        "META1\tmeta_family_copy_burden\tMF1\n",
        encoding="utf-8",
    )
    args = Namespace(
        feature_matrix=str(matrix),
        feature_metadata=str(metadata),
        feature_matrix_sep="\t",
        feature_matrix_read_chunksize=1,
        solver_meta=None,
    )

    predictor_map = _MODULE._load_predictor_map(args, ["A", "B", "C"])
    eager_meta, eager_payload = _MODULE._build_solver_bin_metadata(
        predictor_map,
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
        args=args,
    )
    stream_meta, stream_payload, global_meta = _MODULE._stream_feature_solver_metadata(
        args,
        ["A", "B", "C"],
        set(predictor_map),
        presence_bins=2,
        copy_bins=2,
    )

    assert stream_meta == eager_meta
    assert stream_payload == eager_payload
    assert [item["og_id"] for item in global_meta] == ["DUP1", "XENO1", "META1"]


def test_parametric_null_plan_and_stats_edge_paths():
    with pytest.raises(ValueError, match="Number of null draws"):
        _MODULE._build_plan(["pagel", "iid"], total_draws=0, batch=10, seed=1)

    plan, mode_counts = _MODULE._build_plan(
        ["iid", "clade"], total_draws=5, batch=2, seed=11
    )
    assert mode_counts == {"iid": 3, "clade": 2}
    assert [entry["size"] for entry in plan] == [2, 1, 2]

    ctx = {
        "n_species": 3,
        "block_map": np.array([0, 1, 0], dtype=int),
        "n_blocks": 2,
        "clade_noise": 0.0,
    }
    stats = _MODULE._compute_null_stats(plan, ctx)
    assert set(stats) == {"iid", "clade"}
    assert stats["iid"]["count"] == 9
    assert stats["clade"]["count"] == 6
    assert stats["iid"]["std"] > 0
    assert stats["clade"]["std"] > 0

    with pytest.raises(ValueError, match="Unsupported null mode"):
        _MODULE._generate_chunk(
            {"mode": "unsupported", "size": 1, "np_seed": 1},
            {"n_species": 2},
        )


def test_parametric_calibration_warns_when_isotonic_fallback_is_used(monkeypatch):
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [0.5, 2.0],
            "wald_p": [0.6, 0.04],
        }
    )
    prep = {
        "phenotype": np.array([0.0, 1.0]),
        "phylo_cov": np.eye(2),
        "n_eff": 2.0,
        "species_list": np.array(["A", "B"]),
    }
    args = Namespace(
        null_mode="iid",
        null_mix=None,
        n_null=1,
        null_batch_size=1,
        seed=12,
        species_tree=None,
        clade_noise=0.0,
        skip_null_parquet=True,
        out_prefix="unused",
    )

    monkeypatch.setattr(_MODULE, "estimate_pagels_lambda", lambda *_: (0.0, 0.0))
    monkeypatch.setattr(
        _MODULE,
        "_build_plan",
        lambda *_: ([{"mode": "iid", "size": 2}], {"iid": 2}),
    )
    monkeypatch.setattr(
        _MODULE,
        "_compute_null_stats",
        lambda *_: {"iid": {"mean": 0.0, "std": 1.0}},
    )
    monkeypatch.setattr(_MODULE, "_generate_chunk", lambda *_: np.array([0.1, 0.2]))

    def fail_isotonic(*_args, **_kwargs):
        raise RuntimeError("synthetic isotonic failure")

    monkeypatch.setattr(_MODULE, "isotonic_decreasing_fit", fail_isotonic)

    with pytest.warns(RuntimeWarning, match="falling back to empirical mid-p"):
        out, payload, *_ = _MODULE._parametric_calibration(df, prep, args)

    assert payload["presence_absence"]["mode"] == "empirical"
    assert np.all(np.isfinite(out["p_val_calibrated"]))
