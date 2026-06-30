"""Solver-permutation calibration script tests split from test_calibrate_script."""

import test_calibrate_script as _base

for _name, _value in vars(_base).items():
    if not _name.startswith(("__", "test_")):
        globals()[_name] = _value


def test_solver_permutation_phylo_matched_binned_outputs_metadata(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A_a", "B_b", "C_c", "D_d"], dtype=str),
        phylo_cov=np.eye(4, dtype=float),
        phenotype=np.array([1.0, 0.0, 1.0, 0.0], dtype=float),
        busco=np.array([]),
        covariates=np.empty((4, 0)),
        bridge_weights=np.ones(4, dtype=float),
        pc_covariates=np.empty((4, 0)),
        n_eff=np.array([4.0], dtype=float),
    )
    gw = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG1", "OG2", "OG2", "OG3", "OG3"],
            "test_mode": [
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
                "presence_absence",
                "copy_number",
            ],
            "z_score": [0.2, 0.3, 0.8, 0.4, 1.0, 0.7],
            "wald_p": [0.8, 0.7, 0.4, 0.6, 0.3, 0.5],
        }
    )
    gw_path = tmp_path / "genome.csv"
    gw.to_csv(gw_path, index=False)
    count_path = tmp_path / "counts.tsv"
    pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "A_a": [1, 1, 0],
            "B_b": [0, 1, 1],
            "C_c": [0, 0, 2],
            "D_d": [0, 0, 3],
        }
    ).to_csv(count_path, sep="\t", index=False)

    out_prefix = tmp_path / "cal"
    proc = subprocess.run(
        [
            sys.executable,
            str(_CALIBRATE_PATH),
            "--genome-wide",
            str(gw_path),
            "--prep-npz",
            str(prep_path),
            "--calibration-backend",
            "solver_permutation",
            "--count-matrix",
            str(count_path),
            "--solver-null-scheme",
            "phylo_matched",
            "--solver-null-binning",
            "matched",
            "--solver-null-ogs",
            "3",
            "--solver-null-perms",
            "2",
            "--solver-null-min-pool",
            "1",
            "--solver-presence-bins",
            "3",
            "--solver-copy-bins",
            "2",
            "--solver-reps-per-bin",
            "1",
            "--rho-blend",
            "1.0",
            "--out-prefix",
            str(out_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    out_df = pd.read_csv(tmp_path / "cal_genome_wide_stats.csv")
    for col in (
        "calibration_bin",
        "calibration_null_pool_size",
        "calibration_null_scheme",
        "calibration_null_binning",
        "empirical_p",
        "empirical_q",
        "n_null_replicates",
        "calibration_mode",
        "calibration_status",
        "settings_hash",
        "feature_matrix_hash",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ):
        assert col in out_df.columns
    np.testing.assert_allclose(out_df["empirical_p"], out_df["p_val_calibrated"])
    np.testing.assert_allclose(out_df["empirical_q"], out_df["fdr"])
    assert (
        out_df["n_null_replicates"].tolist()
        == out_df["calibration_null_pool_size"].tolist()
    )
    assert set(out_df["calibration_mode"]) == {"solver_permutation"}
    assert set(out_df["calibration_status"]).issubset({"ok", "global_fallback"})
    assert set(out_df["calibration_null_scheme"]) == {"liability"}
    assert set(out_df["calibration_null_binning"]) == {"matched"}

    cal_payload = json.loads((tmp_path / "cal_calibrator.json").read_text())
    assert cal_payload["solver_null_scheme"] == "phylo_matched"
    assert cal_payload["solver_null_binning"] == "matched"
    assert (
        cal_payload["modes"]["presence_absence"]["solver_null_scheme_resolved"]
        == "liability"
    )
    assert "bins" in cal_payload["modes"]["presence_absence"]


def test_solver_permutation_fit_apply_matches_full_run(tmp_path: Path):
    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = _tiny_solver_calibration_common_args(prep_path, gw_path, count_path)
    full_prefix = tmp_path / "full"
    proc = subprocess.run(
        [*common, "--out-prefix", str(full_prefix)],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    shard0 = tmp_path / "null0.csv"
    shard1 = tmp_path / "null1.csv"
    for idx, shard in enumerate([shard0, shard1]):
        proc = subprocess.run(
            [
                *common,
                "--solver-null-task",
                "fit",
                "--solver-null-n-chunks",
                "2",
                "--solver-null-chunk-index",
                str(idx),
                "--solver-null-output",
                str(shard),
                "--out-prefix",
                str(tmp_path / f"fit{idx}"),
            ],
            env=_SUBPROCESS_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert shard.exists()

    apply_prefix = tmp_path / "apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(tmp_path / "null*.csv"),
            "--out-prefix",
            str(apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    full_df = _sorted_solver_results(tmp_path / "full_genome_wide_stats.csv")
    apply_df = _sorted_solver_results(tmp_path / "apply_genome_wide_stats.csv")
    _assert_solver_calibration_results_equal(full_df, apply_df)
    assert set(pd.read_csv(shard0)["task_index"]).isdisjoint(
        set(pd.read_csv(shard1)["task_index"])
    )

    packed_dir = tmp_path / "packed_nulls"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "2",
            "--solver-null-output-dir",
            str(packed_dir),
            "--out-prefix",
            str(tmp_path / "packed_fit"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (packed_dir / "chunk0.parquet").exists()
    assert (packed_dir / "chunk1.parquet").exists()
    assert (packed_dir / "manifest.json").exists()
    packed_meta = json.loads((packed_dir / "chunk0.parquet.json").read_text())
    assert packed_meta["settings_hash"]
    assert packed_meta["dedup_enabled"] is True

    packed_apply_prefix = tmp_path / "packed_apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(packed_dir / "chunk*.parquet"),
            "--out-prefix",
            str(packed_apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    packed_apply_df = _sorted_solver_results(
        tmp_path / "packed_apply_genome_wide_stats.csv"
    )
    _assert_solver_calibration_results_equal(full_df, packed_apply_df)

    packed_single_dir = tmp_path / "packed_single_worker_nulls"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "1",
            "--solver-null-output-dir",
            str(packed_single_dir),
            "--out-prefix",
            str(tmp_path / "packed_single_fit"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    packed_single_apply_prefix = tmp_path / "packed_single_apply"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(packed_single_dir / "chunk*.parquet"),
            "--out-prefix",
            str(packed_single_apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    packed_single_apply_df = _sorted_solver_results(
        tmp_path / "packed_single_apply_genome_wide_stats.csv"
    )
    _assert_solver_calibration_results_equal(full_df, packed_single_apply_df)

    sequential_rows = pd.concat(
        [pd.read_csv(shard0), pd.read_csv(shard1)], ignore_index=True
    )
    packed_rows = pd.concat(
        [
            pd.read_parquet(packed_dir / "chunk0.parquet"),
            pd.read_parquet(packed_dir / "chunk1.parquet"),
        ],
        ignore_index=True,
    )
    packed_single_rows = pd.concat(
        [
            pd.read_parquet(packed_single_dir / "chunk0.parquet"),
            pd.read_parquet(packed_single_dir / "chunk1.parquet"),
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(sequential_rows),
        _sort_solver_null_rows(packed_rows),
        check_dtype=False,
    )
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(sequential_rows),
        _sort_solver_null_rows(packed_single_rows),
        check_dtype=False,
    )


def test_solver_permutation_add_pval_fields_fit_apply(tmp_path: Path):
    assert _MODULE._empty_pval_add_columns is package_empty_pval_add_columns
    assert _MODULE._apply_score_empirical_fields is package_apply_score_empirical_fields
    assert _MODULE._apply_tail_fields is package_apply_tail_fields
    assert (
        _MODULE._load_solver_null_pools_for_column
        is package_load_solver_null_pools_for_column
    )
    assert _MODULE._flatten_mode_null_pool is package_flatten_mode_null_pool
    assert _MODULE._pool_for_calibration_row is package_pool_for_calibration_row
    assert _MODULE._tail_extrapolated_p is package_tail_extrapolated_p

    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = [
        *_tiny_solver_calibration_common_args(prep_path, gw_path, count_path),
        "--add-pval-fields",
    ]
    shard = tmp_path / "null_adds.csv"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-output",
            str(shard),
            "--out-prefix",
            str(tmp_path / "fit_adds"),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    shard_df = pd.read_csv(shard)
    assert {
        "score_z",
        "score_p_asymptotic",
        "score_p_spa",
        "score_spa_status",
        "score_spa_iterations",
    }.issubset(shard_df.columns)
    assert shard_df["score_z"].notna().any()

    apply_prefix = tmp_path / "apply_adds"
    proc = subprocess.run(
        [
            *common,
            "--solver-null-task",
            "apply",
            "--solver-null-input",
            str(shard),
            "--out-prefix",
            str(apply_prefix),
        ],
        env=_SUBPROCESS_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = pd.read_csv(tmp_path / "apply_adds_genome_wide_stats.csv")
    expected = {
        "score_z",
        "score_p_asymptotic",
        "score_p_empirical",
        "score_q_empirical",
        "score_empirical_status",
        "score_p_spa",
        "score_spa_status",
        "score_spa_iterations",
        "firth_status",
        "firth_p",
        "rank_abs_z",
        "rank_score_p_asymptotic",
        "rank_score_p_spa",
        "rank_score_p_empirical",
        "rank_tail_extrapolated",
        "rank_empirical_then_abs_z",
        "p_tail_extrapolated",
        "tail_fit_status",
    }
    assert expected.issubset(out.columns)
    assert out["score_status"].eq("ok").any()
    assert out["score_empirical_status"].eq("ok").any()
    assert (
        out["score_spa_status"]
        .isin(["ok", "normal_fallback_near_mean", "ok_boundary", "not_testable"])
        .any()
    )
    spa_ok = out["score_spa_status"].isin(
        ["ok", "normal_fallback_near_mean", "ok_boundary"]
    )
    assert out.loc[spa_ok, "score_p_spa"].between(0.0, 1.0).all()
    assert out["rank_empirical_then_abs_z"].notna().all()


def test_solver_null_packed_rerun_is_deterministic_and_resume_skips(
    tmp_path: Path,
):
    prep_path, gw_path, count_path = _write_tiny_solver_calibration_inputs(tmp_path)
    common = _tiny_solver_calibration_common_args(prep_path, gw_path, count_path)

    def run_fit(output_dir: Path, out_prefix: Path, *, resume: bool = False):
        command = [
            *common,
            "--solver-null-task",
            "fit",
            "--solver-null-n-chunks",
            "2",
            "--solver-null-chunk-indices",
            "0-1",
            "--solver-null-workers",
            "1",
            "--solver-null-output-dir",
            str(output_dir),
            "--out-prefix",
            str(out_prefix),
        ]
        if resume:
            command.append("--resume")
        proc = subprocess.run(
            command,
            env=_SUBPROCESS_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return proc

    dir_a = tmp_path / "det_a"
    dir_b = tmp_path / "det_b"
    run_fit(dir_a, tmp_path / "det_a_fit")
    clean_manifest_a = json.loads((dir_a / "manifest.json").read_text())
    before_hashes = {
        name: _MODULE._file_sha256(dir_a / name)
        for name in [
            "chunk0.parquet",
            "chunk0.parquet.json",
            "chunk1.parquet",
            "chunk1.parquet.json",
        ]
    }
    resume_proc = run_fit(dir_a, tmp_path / "det_a_resume_fit", resume=True)
    assert "resume: skipping completed solver-null chunk 0" in resume_proc.stdout
    assert "resume: skipping completed solver-null chunk 1" in resume_proc.stdout
    assert before_hashes == {
        name: _MODULE._file_sha256(dir_a / name)
        for name in [
            "chunk0.parquet",
            "chunk0.parquet.json",
            "chunk1.parquet",
            "chunk1.parquet.json",
        ]
    }
    resume_manifest = json.loads((dir_a / "manifest.json").read_text())
    assert resume_manifest["resume"] is True

    run_fit(dir_b, tmp_path / "det_b_fit")

    def normalized_manifest(output_dir: Path) -> dict:
        payload = json.loads((output_dir / "manifest.json").read_text())
        payload["outputs"] = [Path(path).name for path in payload["outputs"]]
        return payload

    clean_manifest_a["outputs"] = [
        Path(path).name for path in clean_manifest_a["outputs"]
    ]
    assert clean_manifest_a == normalized_manifest(dir_b)
    for chunk_name in ["chunk0.parquet", "chunk1.parquet"]:
        meta_a = json.loads((dir_a / f"{chunk_name}.json").read_text())
        meta_b = json.loads((dir_b / f"{chunk_name}.json").read_text())
        assert meta_a["settings_hash"] == meta_b["settings_hash"]
        assert meta_a["task_count_chunk"] == meta_b["task_count_chunk"]
        assert meta_a["finite_z"] == meta_b["finite_z"]
        assert meta_a["dedup_enabled"] == meta_b["dedup_enabled"]
        assert meta_a["unique_signatures"] == meta_b["unique_signatures"]
        assert meta_a["expanded_rows"] == meta_b["expanded_rows"]
        assert meta_a["output_hash_sha256"] == meta_b["output_hash_sha256"]
        assert _MODULE._file_sha256(dir_a / chunk_name) == _MODULE._file_sha256(
            dir_b / chunk_name
        )
        pd.testing.assert_frame_equal(
            _sort_solver_null_rows(pd.read_parquet(dir_a / chunk_name)),
            _sort_solver_null_rows(pd.read_parquet(dir_b / chunk_name)),
        )


def test_cached_solver_design_reuses_identical_phenotype_design():
    prep = {
        "phenotype": np.array([0.0, 1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(4),
        "busco": np.array([0.9, 0.8, 0.95, 0.85]),
        "covariates": None,
        "pc_covariates": None,
        "n_eff": 4.0,
    }
    _MODULE._SOLVER_DESIGN_CACHE.clear()
    first = _MODULE._cached_solver_design(
        prep=prep,
        phenotype=prep["phenotype"],
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    second = _MODULE._cached_solver_design(
        prep=prep,
        phenotype=prep["phenotype"].copy(),
        neff_threshold=15.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    assert len(_MODULE._SOLVER_DESIGN_CACHE) == 1
    assert first[0] is second[0]
    assert first[1] is second[1]
    assert first[2] is second[2]


def test_solver_result_for_mode_forwards_exact_solver_options(monkeypatch):
    captured = {}

    def fake_solve_glmm_robust(_x, _y, _P, **kwargs):
        captured.update(kwargs)
        return {"z_beta": 1.0, "method": "fake"}

    monkeypatch.setattr(_MODULE, "solve_glmm_robust", fake_solve_glmm_robust)
    prep = {
        "species_list": ["A", "B", "C", "D"],
        "phenotype": np.array([1.0, 0.0, 1.0, 0.0]),
        "phylo_cov": np.eye(4),
        "busco": None,
        "covariates": None,
        "pc_covariates": None,
    }

    _solver_result_for_mode(
        prep=prep,
        phenotype=np.array([1.0, 0.0, 1.0, 0.0]),
        response=np.array([0.0, 1.0, 0.0, 1.0]),
        family="bernoulli",
        ridge_lambda=0.2,
        neff_threshold=12.0,
        rho_blend=0.0,
        pad_length=4,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
        solver_backend="exact_pql",
        max_pql_dim=88,
        pql_iterations=2,
        solver_maxiter=111,
        firth_policy="auto",
        firth_max_iter=19,
        firth_tol=3e-4,
    )

    opts = captured["options"]
    assert captured["solver_backend"] == "exact_pql"
    assert opts.max_pql_dim == 88
    assert opts.pql_iterations == 2
    assert opts.maxiter == 111
    assert opts.firth_policy == "auto"
    assert opts.firth_max_iter == 19
    assert opts.firth_tol == 3e-4


def test_solver_null_chunk_helpers_partition_tasks():
    assert _MODULE._solver_null_chunk_task_count(10, 3, 0) == 4
    assert _MODULE._solver_null_chunk_task_count(10, 3, 1) == 3
    assert _MODULE._solver_null_chunk_task_count(10, 3, 2) == 3
    assert _MODULE._solver_null_chunk_task_count(2, 4, 3) == 0

    assigned = {
        chunk: [
            task
            for task in range(10)
            if _MODULE._task_belongs_to_solver_null_chunk(task, 3, chunk)
        ]
        for chunk in range(3)
    }
    assert assigned == {0: [0, 3, 6, 9], 1: [1, 4, 7], 2: [2, 5, 8]}

    with pytest.raises(ValueError, match="solver-null-chunk-index"):
        _MODULE._solver_null_chunk_task_count(10, 3, 3)


def test_solver_null_chunk_index_parser_and_packed_output_paths(tmp_path: Path):
    assert (
        _MODULE._parse_solver_null_chunk_indices
        is package_parse_solver_null_chunk_indices
    )
    assert (
        _MODULE._resolve_solver_null_chunk_indices
        is package_resolve_solver_null_chunk_indices
    )
    assert _MODULE._solver_null_output_path is package_solver_null_output_path

    assert _MODULE._parse_solver_null_chunk_indices("0,1,5-7,1") == [
        0,
        1,
        5,
        6,
        7,
    ]
    for spec in ["", "1-", "-1", "3-2", "a", "0,,1"]:
        with pytest.raises(ValueError, match="solver-null-chunk-indices"):
            _MODULE._parse_solver_null_chunk_indices(spec)

    args = Namespace(
        solver_null_n_chunks=10,
        solver_null_chunk_index=2,
        solver_null_chunk_indices=None,
        solver_null_output_dir=None,
        solver_null_output=None,
        out_prefix=str(tmp_path / "cal"),
    )
    assert _MODULE._resolve_solver_null_chunk_indices(args) == [2]
    args.solver_null_chunk_indices = "0,3-4"
    assert _MODULE._resolve_solver_null_chunk_indices(args) == [0, 3, 4]
    args.solver_null_chunk_indices = "10"
    with pytest.raises(ValueError, match="solver-null-chunk-index"):
        _MODULE._resolve_solver_null_chunk_indices(args)

    args.solver_null_output_dir = str(tmp_path / "chunks")
    args.solver_null_output = None
    assert (
        _MODULE._solver_null_output_path(args, 5)
        == tmp_path / "chunks" / "chunk5.parquet"
    )


def test_solver_null_shard_io_helpers_write_rows_and_metadata(tmp_path: Path):
    assert _MODULE._SOLVER_NULL_COLUMNS is PACKAGE_SOLVER_NULL_COLUMNS
    assert (
        _MODULE._package_write_solver_null_fit_chunk
        is package_write_solver_null_fit_chunk
    )
    assert _MODULE._write_solver_null_rows is package_write_solver_null_rows
    assert (
        _MODULE._write_solver_null_fit_metadata
        is package_write_solver_null_fit_metadata
    )
    assert _MODULE._solver_null_fit_metadata is package_solver_null_fit_metadata
    assert _MODULE._optional_array_sha256 is package_optional_array_sha256
    assert (
        _MODULE._solver_null_response_signature
        is package_solver_null_response_signature
    )

    args = Namespace(solver_null_output=None, out_prefix=str(tmp_path / "cal"))
    assert (
        _MODULE._solver_null_output_path(args, 2)
        == tmp_path / "cal_null_chunk2.parquet"
    )

    explicit = Namespace(
        solver_null_output=str(tmp_path / "custom.csv"), out_prefix="x"
    )
    assert _MODULE._solver_null_output_path(explicit, 0) == tmp_path / "custom.csv"

    rows = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "orthogroup_id": "OG1",
            "perm_index": 0,
            "task_index": 1,
            "z": 1.2,
            "settings_hash": "hash1",
        }
    ]
    out_csv = tmp_path / "nested" / "nulls.csv"
    out_df = _MODULE._write_solver_null_rows(rows, out_csv)

    assert out_df.columns.tolist() == _MODULE._SOLVER_NULL_COLUMNS
    assert pd.read_csv(out_csv)["z"].tolist() == [1.2]

    metadata = _MODULE._solver_null_fit_metadata(
        state={"settings_hash": "hash1", "settings_payload": {"x": 1}},
        total_task_count=10,
        selected_task_count=4,
        finite_z=1,
        finite_by_mode=Counter({"presence_absence": 1}),
        nonfinite_by_mode=Counter({"copy_number": 2}),
        error_by_mode=Counter({"copy_number": 1}),
        selected_by_mode=Counter({"presence_absence": 4}),
        selected_by_bin=Counter({"presence_absence:global": 4}),
    )
    meta_path = _MODULE._write_solver_null_fit_metadata(out_csv, metadata)
    loaded_meta = json.loads(meta_path.read_text())

    assert loaded_meta["settings_hash"] == "hash1"
    assert loaded_meta["task_count_total"] == 10
    assert loaded_meta["finite_by_mode"] == {"presence_absence": 1}


def test_solver_null_atomic_write_does_not_publish_failed_partial(
    tmp_path: Path, monkeypatch
):
    out_csv = tmp_path / "nulls.csv"
    original_to_csv = pd.DataFrame.to_csv

    def fail_to_csv(self, path, *args, **kwargs):
        original_to_csv(self, path, *args, **kwargs)
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_to_csv)
    with pytest.raises(RuntimeError, match="synthetic write failure"):
        _MODULE._write_solver_null_rows(
            [{"mode": "presence_absence", "bin_id": "global", "z": 1.0}],
            out_csv,
            atomic=True,
        )

    assert not out_csv.exists()
    assert list(tmp_path.glob(".nulls.csv.*.tmp")) == []


def test_solver_null_resume_validates_metadata_and_settings_hash(tmp_path: Path):
    assert _MODULE._file_sha256 is package_file_sha256
    assert _MODULE._write_json_atomic is package_write_json_atomic
    assert (
        _MODULE._validate_completed_solver_null_chunk
        is package_validate_completed_solver_null_chunk
    )

    output = tmp_path / "chunk0.csv"
    state = {"settings_hash": "hash1", "settings_payload": {"x": 1}}
    rows = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "orthogroup_id": "OG1",
            "perm_index": 0,
            "task_index": 0,
            "z": 0.5,
            "settings_hash": "hash1",
            "signature_id": "sig1",
            "signature_member_count": 1,
        }
    ]
    _MODULE._write_solver_null_rows(rows, output, atomic=True)
    metadata = _MODULE._solver_null_fit_metadata(
        state=state,
        total_task_count=1,
        selected_task_count=1,
        finite_z=1,
        finite_by_mode=Counter({"presence_absence": 1}),
        nonfinite_by_mode=Counter(),
        error_by_mode=Counter(),
        selected_by_mode=Counter({"presence_absence": 1}),
        selected_by_bin=Counter({"presence_absence:global": 1}),
        chunk_index=0,
        n_chunks=1,
        output_hash=_MODULE._file_sha256(output),
    )
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)

    assert _MODULE._validate_completed_solver_null_chunk(
        output=output, state=state, n_chunks=1, chunk_index=0
    )

    meta_path = output.with_suffix(output.suffix + ".json")
    meta_path.unlink()
    assert not _MODULE._validate_completed_solver_null_chunk(
        output=output, state=state, n_chunks=1, chunk_index=0
    )

    meta_path.write_text("{not-json")
    with pytest.raises(ValueError, match="Invalid solver-null metadata JSON"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    metadata["settings_hash"] = "hash1"
    metadata["output_hash_sha256"] = "wrong"
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="output hash mismatch"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    metadata["output_hash_sha256"] = None
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    pd.DataFrame({"mode": ["presence_absence"], "settings_hash": ["hash1"]}).to_csv(
        output, index=False
    )
    with pytest.raises(ValueError, match="required columns"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )

    _MODULE._write_solver_null_rows(rows, output, atomic=True)
    metadata["settings_hash"] = "stale"
    _MODULE._write_solver_null_fit_metadata(output, metadata, atomic=True)
    with pytest.raises(ValueError, match="settings hash"):
        _MODULE._validate_completed_solver_null_chunk(
            output=output, state=state, n_chunks=1, chunk_index=0
        )


def test_solver_null_dedup_enabled_disabled_expanded_outputs_match(
    tmp_path: Path, monkeypatch
):
    prep = {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "covariates": None,
        "pc_covariates": None,
        "busco": None,
    }
    common_args = dict(
        resume=False,
        ridge_lambda=0.25,
        neff_threshold=15.0,
        rho_blend=1.0,
        bridge_scale=5.0,
        bridge_r2_disable=0.95,
    )
    args = Namespace(**common_args, solver_null_dedup=True)
    state = {
        "settings_hash": "hash1",
        "settings_payload": {"x": 1},
        "resolved_binning": "global",
        "selected_ogs": ["OG1", "OG2", "OG3"],
        "predictor_map": {
            "OG1": (np.array([1.0, 0.0, 1.0]), np.array([2.0, 0.0, 2.0])),
            "OG2": (np.array([1.0, 0.0, 1.0]), np.array([2.0, 0.0, 2.0])),
            "OG3": (
                np.array([1.0, 0.0, 1.000001]),
                np.array([2.0, 0.0, 2.000001]),
            ),
        },
        "null_phenotypes": np.array([[1.0, 0.0, 1.0]]),
        "null_response_permutation_indices": None,
        "pad_length": 3,
        "args": args,
    }
    calls = []

    def fake_solve(_prep, _args, _state, response, family, _null_pheno):
        calls.append((tuple(np.asarray(response, float)), family))
        return float(np.sum(np.asarray(response, float))) + (
            0.5 if family == "poisson" else 0.0
        )

    monkeypatch.setattr(_MODULE, "_solve_z_for_fit", fake_solve)
    output = tmp_path / "dedup_enabled.csv"
    _MODULE._write_solver_null_fit_chunk(
        prep=prep,
        args=args,
        state=state,
        total_task_count=6,
        n_chunks=1,
        chunk_index=0,
        output=output,
    )

    out = pd.read_csv(output)
    assert len(calls) == 4
    assert len(out) == 6

    dedup_meta = json.loads(output.with_suffix(output.suffix + ".json").read_text())
    assert dedup_meta["dedup_enabled"] is True
    assert dedup_meta["unique_signatures"] == 4
    assert dedup_meta["expanded_rows"] == 6
    assert dedup_meta["dedup_ratio"] == pytest.approx(4 / 6)

    by_signature = out.groupby("signature_id").agg(
        member_count=("signature_member_count", "first"),
        n_rows=("orthogroup_id", "size"),
        n_orthogroups=("orthogroup_id", "nunique"),
    )
    assert sorted(by_signature["member_count"].tolist()) == [1, 1, 2, 2]
    assert sorted(by_signature["n_rows"].tolist()) == [1, 1, 2, 2]
    assert sorted(by_signature["n_orthogroups"].tolist()) == [1, 1, 2, 2]

    calls.clear()
    no_dedup_args = Namespace(**common_args, solver_null_dedup=False)
    no_dedup_output = tmp_path / "dedup_disabled.csv"
    _MODULE._write_solver_null_fit_chunk(
        prep=prep,
        args=no_dedup_args,
        state={**state, "args": no_dedup_args},
        total_task_count=6,
        n_chunks=1,
        chunk_index=0,
        output=no_dedup_output,
    )
    no_dedup_out = pd.read_csv(no_dedup_output)
    assert len(calls) == 6
    no_dedup_meta = json.loads(
        no_dedup_output.with_suffix(no_dedup_output.suffix + ".json").read_text()
    )
    assert no_dedup_meta["dedup_enabled"] is False
    assert no_dedup_meta["unique_signatures"] == 6
    assert no_dedup_meta["expanded_rows"] == 6
    pd.testing.assert_frame_equal(
        _sort_solver_null_rows(
            out.drop(columns=["signature_id", "signature_member_count"])
        ),
        _sort_solver_null_rows(
            no_dedup_out.drop(columns=["signature_id", "signature_member_count"])
        ),
        check_dtype=False,
    )

    near_task = {
        "mode": "presence_absence",
        "bin_id": "global",
        "response": np.array([1.0, 0.0, 1.000001]),
        "family": "bernoulli",
        "null_pheno": np.array([1.0, 0.0, 1.0]),
    }
    base_task = {
        **near_task,
        "response": np.array([1.0, 0.0, 1.0]),
    }
    assert _MODULE._solver_null_response_signature(
        prep=prep, args=args, state=state, task=base_task
    ) != _MODULE._solver_null_response_signature(
        prep=prep, args=args, state=state, task=near_task
    )


def test_load_solver_null_pools_validates_shards(tmp_path: Path):
    valid = tmp_path / "valid.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence", "presence_absence", "copy_number"],
            "bin_id": ["global", "global", "b1"],
            "z": [1.0, np.nan, -2.0],
            "settings_hash": ["abc", "abc", "abc"],
        }
    ).to_csv(valid, index=False)

    pools = _MODULE._load_solver_null_pools([valid], {"abc", "legacy"})

    assert pools["presence_absence"]["global"] == [1.0]
    assert pools["copy_number"]["b1"] == [-2.0]

    missing = tmp_path / "missing.csv"
    pd.DataFrame({"mode": ["presence_absence"], "settings_hash": ["abc"]}).to_csv(
        missing, index=False
    )
    with pytest.raises(ValueError, match="required columns"):
        _MODULE._load_solver_null_pools([missing], "abc")

    mixed_valid = tmp_path / "mixed_valid.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence", "copy_number"],
            "bin_id": ["global", "b1"],
            "z": [0.25, -0.25],
            "settings_hash": ["abc", "legacy"],
        }
    ).to_csv(mixed_valid, index=False)
    pools = _MODULE._load_solver_null_pools([mixed_valid], ["abc", "legacy"])
    assert pools["presence_absence"]["global"] == [0.25]
    assert pools["copy_number"]["b1"] == [-0.25]

    compatible = tmp_path / "compatible.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence"],
            "bin_id": ["global"],
            "z": [1.5],
            "settings_hash": ["adaptive-stage"],
            "compatibility_hash": ["compat"],
        }
    ).to_csv(compatible, index=False)
    pools = _MODULE._load_solver_null_pools(
        [compatible], "pilot-stage", expected_compatibility_hash="compat"
    )
    assert pools["presence_absence"]["global"] == [1.5]

    mismatch = tmp_path / "mismatch.csv"
    pd.DataFrame(
        {
            "mode": ["presence_absence"],
            "bin_id": ["global"],
            "z": [1.0],
            "settings_hash": ["wrong"],
        }
    ).to_csv(mismatch, index=False)
    with pytest.raises(ValueError, match="settings hash mismatch"):
        _MODULE._load_solver_null_pools([mismatch], "abc")

    with pytest.raises(ValueError, match="solver-null-input is required"):
        _MODULE._load_solver_null_pools([], "abc")


def test_solver_pool_apply_helpers_global_payload_and_columns():
    assert (
        _MODULE._init_solver_calibration_columns
        is package_init_solver_calibration_columns
    )
    assert (
        _MODULE._mark_not_testable_calibration is package_mark_not_testable_calibration
    )
    assert _MODULE._solver_pool_payload_common is package_solver_pool_payload_common
    assert _MODULE._calibrate_binned_solver_rows is package_calibrate_binned_solver_rows
    assert _MODULE._binned_solver_pool_payload is package_binned_solver_pool_payload
    assert _MODULE._package_apply_solver_pools_to_df is package_apply_solver_pools_to_df

    df = pd.DataFrame({"orthogroup_id": ["OG1"], "test_mode": ["presence_absence"]})
    state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG1", "OG2"],
    }
    initialized = _MODULE._init_solver_calibration_columns(df, state)

    assert initialized["calibration_null_scheme"].tolist() == ["liability"]
    assert initialized["calibration_null_binning"].tolist() == ["global"]
    assert initialized["calibration_null_pool_size"].tolist() == [0]

    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=5,
    )
    obs_z = np.array([0.2, 1.0], dtype=float)
    p_cal, payload, lambda_raw, lambda_cal = _MODULE._calibrate_global_solver_pool(
        obs_z,
        np.array([-1.0, 0.0, 1.0], dtype=float),
        args=args,
        state=state,
        mode_name="presence_absence",
    )

    assert np.all(np.isfinite(p_cal))
    assert payload["solver_null_ogs"] == 2
    assert payload["solver_null_scheme_resolved"] == "liability"
    assert payload["solver_null_perms"] == 5
    np.testing.assert_allclose(payload["lambda_gc"], lambda_raw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        payload["lambda_gc_calibrated"], lambda_cal, rtol=0, atol=1e-12
    )


def test_binned_solver_pool_helpers_handle_bin_pool_fallback_and_unavailable():
    sub = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "z_score": [0.2, 1.0, 2.0],
        }
    )
    mode_meta = {
        "presence_absence": {
            "OG1": {"bin": "b1"},
            "OG2": {"bin": "b2"},
        }
    }
    bin_pools = {"presence_absence": {"b1": [0.0, 0.5], "b2": [1.5]}}

    (
        p_cal,
        row_bins,
        row_pool_sizes,
        fallback_count,
        unavailable_count,
        global_pool,
    ) = _MODULE._calibrate_binned_solver_rows(
        sub,
        mode_name="presence_absence",
        mode_meta=mode_meta,
        bin_pools=bin_pools,
        min_pool=2,
    )

    assert row_bins == [
        "presence_absence:b1",
        "presence_absence:b2:global_fallback",
        "unavailable",
    ]
    assert row_pool_sizes == [2, 3, 0]
    assert fallback_count == 1
    assert unavailable_count == 1
    assert global_pool.tolist() == [0.0, 0.5, 1.5]
    assert np.isfinite(p_cal[0])
    assert np.isfinite(p_cal[1])
    assert np.isnan(p_cal[2])

    args = Namespace(
        solver_null_scheme="phylo_matched",
        solver_null_perms=4,
        solver_reps_per_bin=2,
        solver_representative_min_raw_p=0.25,
    )
    state = {"resolved_scheme": "liability", "resolved_binning": "matched"}
    payload = _MODULE._binned_solver_pool_payload(
        args=args,
        state=state,
        mode_name="presence_absence",
        selected_by_mode={"presence_absence": {"b1": ["OG1"], "b2": ["OG2"]}},
        bin_payload={"presence_absence": {"edges": [0.0, 1.0]}},
        bin_pools=bin_pools,
        global_pool=global_pool,
        fallback_count=fallback_count,
        unavailable_count=unavailable_count,
        lambda_gc=1.5,
        lambda_gc_cal=0.9,
    )

    assert payload["mode"] == "solver_permutation_binned_empirical"
    assert payload["solver_null_ogs"] == 2
    assert payload["global_fallback_rows"] == 1
    assert payload["unavailable_rows"] == 1
    assert payload["bins"]["b1"]["representative_ogs"] == ["OG1"]
    assert payload["bins"]["b2"]["null_pool_size"] == 1
    assert payload["lambda_gc_calibrated"] == 0.9


def test_apply_solver_pools_to_df_global_and_matched_paths():
    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "presence_absence"],
            "z_score": [0.2, 1.0],
        }
    )
    global_state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG1"],
        "lam_hat": 0.4,
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        global_state,
        {"presence_absence": {"global": [0.0, 0.5, 1.5]}},
    )

    assert out["calibration_bin"].tolist() == ["global", "global"]
    assert out["calibration_null_pool_size"].tolist() == [3, 3]
    assert payload["presence_absence"]["solver_null_ogs"] == 1
    assert set(raw) == {"presence_absence"}
    assert set(cal) == {"presence_absence"}
    assert lam == 0.4

    matched_state = {
        "resolved_scheme": "liability",
        "resolved_binning": "matched",
        "lam_hat": 0.7,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "b1"},
                "OG2": {"bin": "b2"},
            }
        },
        "bin_payload": {"presence_absence": {"edges": [0.0, 1.0]}},
        "selected_by_mode": {"presence_absence": {"b1": ["OG1"]}},
    }
    out, payload, _raw, _cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        matched_state,
        {"presence_absence": {"b1": [0.0, 0.5], "b2": [1.5]}},
    )

    assert out["calibration_bin"].tolist() == [
        "presence_absence:b1",
        "presence_absence:b2",
    ]
    assert payload["presence_absence"]["solver_null_binning"] == "matched"
    assert lam == 0.7


def test_apply_solver_pools_to_df_neutralizes_not_testable_rows():
    assert _MODULE._result_testable_mask is package_result_testable_mask
    assert (
        _MODULE._standardize_v1_result_columns is package_standardize_v1_result_columns
    )
    assert _MODULE._safe_numeric_series is package_safe_numeric_series
    assert _MODULE._effect_direction_series is package_effect_direction_series
    assert (
        _MODULE._calibration_result_provenance_fields
        is package_calibration_result_provenance_fields
    )
    assert _MODULE._calibration_status_series is package_calibration_status_series
    assert _MODULE._ensure_v1_identity_columns is package_ensure_v1_identity_columns
    assert (
        _MODULE._ensure_v1_trait_and_null_counts
        is package_ensure_v1_trait_and_null_counts
    )
    assert (
        _MODULE._ensure_v1_calibration_columns is package_ensure_v1_calibration_columns
    )
    assert (
        _MODULE._ensure_v1_solver_status_columns
        is package_ensure_v1_solver_status_columns
    )
    assert _MODULE._ensure_v1_firth_columns is package_ensure_v1_firth_columns
    assert _MODULE._ensure_v1_score_columns is package_ensure_v1_score_columns
    assert _MODULE._rank_by_mode is package_rank_by_mode
    assert _MODULE._ensure_v1_rank_columns is package_ensure_v1_rank_columns
    assert _MODULE._optional_numeric_array_hash is package_optional_numeric_array_hash
    assert _MODULE._path_hash_payload is package_path_hash_payload
    assert _MODULE._orthoglmm_version is package_orthoglmm_version

    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="phylo_matched",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
        calibration_backend="solver_permutation",
        top_n=10,
    )
    prep = {"phenotype": np.array([0.0, 1.0])}
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG_const", "OG_hit", "OG_mid"],
            "test_mode": ["presence_absence"] * 3,
            "z_score": [0.0, 2.0, 0.5],
            "wald_p": [1.0, 0.01, 0.4],
            "testable": [False, True, True],
            "solver_failed": [False, False, False],
        }
    )
    state = {
        "resolved_scheme": "liability",
        "resolved_binning": "global",
        "selected_ogs": ["OG_hit"],
        "lam_hat": 0.4,
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df,
        args,
        state,
        {"presence_absence": {"global": [-2.0, 0.0, 2.0]}},
    )
    diagnosed = _MODULE._add_calibration_diagnostics(out, payload, raw, cal)
    diagnosed["fdr"] = _MODULE.bh_fdr_testable_neutral(
        diagnosed["p_val_calibrated"].to_numpy(),
        _MODULE._result_testable_mask(diagnosed).to_numpy(),
    )
    final = _MODULE._standardize_v1_result_columns(diagnosed, args=args, prep=prep)
    top = rank_top_candidates(final, args.top_n)

    const = final.loc[final["orthogroup_id"].eq("OG_const")].iloc[0]
    assert const["p_val_calibrated"] == 1.0
    assert const["empirical_p"] == 1.0
    assert const["fdr"] == 1.0
    assert const["empirical_q"] == 1.0
    assert const["calibration_status"] == "not_testable"
    assert const["calibration_failed"] == False
    assert const["solver_failed"] == False
    assert payload["presence_absence"]["not_testable_rows"] == 1
    assert "OG_const" not in set(top["orthogroup_id"])

    testable = final["orthogroup_id"].isin(["OG_hit", "OG_mid"])
    expected = bh_fdr(final.loc[testable, "p_val_calibrated"].to_numpy())
    np.testing.assert_allclose(final.loc[testable, "fdr"], expected, rtol=0, atol=1e-12)


def test_apply_solver_pools_to_df_hybrid_uses_mode_specific_binning():
    args = Namespace(
        solver_null_min_pool=1,
        solver_null_scheme="fixed_trait_clade",
        solver_null_perms=3,
        solver_reps_per_bin=1,
        solver_representative_min_raw_p=0.0,
    )
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG1", "OG2"],
            "test_mode": [
                "presence_absence",
                "presence_absence",
                "copy_number",
                "copy_number",
            ],
            "z_score": [0.2, 1.0, 0.3, 1.2],
        }
    )
    state = {
        "resolved_scheme": "fixed_trait_clade",
        "resolved_binning": "hybrid",
        "lam_hat": 0.2,
        "mode_meta": {
            "presence_absence": {
                "OG1": {"bin": "p1"},
                "OG2": {"bin": "p2"},
            },
            "copy_number": {
                "OG1": {"bin": "c1"},
                "OG2": {"bin": "c2"},
            },
        },
        "bin_payload": {
            "presence_absence": {"edges": [0.0, 1.0]},
            "copy_number": {"edges": [0.0, 1.0]},
        },
        "selected_by_mode": {
            "presence_absence": {"p1": ["OG1"], "p2": ["OG2"]},
            "copy_number": {"c1": ["OG1"], "c2": ["OG2"]},
        },
    }
    pools = {
        "presence_absence": {"p1": [0.0, 0.5], "p2": [1.5]},
        "copy_number": {"c1": [0.0, 0.4], "c2": [0.8]},
    }

    out, payload, raw, cal, lam = _MODULE._apply_solver_pools_to_df(
        df, args, state, pools
    )

    assert out["calibration_bin"].tolist() == [
        "presence_absence:p1",
        "presence_absence:p2",
        "copy_number:global",
        "copy_number:global",
    ]
    assert out["calibration_null_pool_size"].tolist() == [2, 1, 3, 3]
    assert payload["presence_absence"]["mode_null_binning"] == "matched"
    assert payload["copy_number"]["mode_null_binning"] == "global"
    assert payload["copy_number"]["source_bins"] == {"c1": 2, "c2": 1}
    assert payload["copy_number"]["solver_null_ogs"] == 2
    assert set(raw) == {"presence_absence", "copy_number"}
    assert set(cal) == {"presence_absence", "copy_number"}
    assert lam == 0.2
