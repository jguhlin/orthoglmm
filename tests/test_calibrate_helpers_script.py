"""Calibration helper script tests split from test_calibrate_script."""

import test_calibrate_script as _base

for _name, _value in vars(_base).items():
    if not _name.startswith(("__", "test_")):
        globals()[_name] = _value


def test_solver_null_helper_edges_and_metadata(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    np.savez(
        prep_path,
        species_list=np.array(["A", "B", "C"], dtype=object),
        phenotype=np.array([1.0, 0.0, 1.0]),
        phylo_cov=np.eye(3),
        covariates=np.empty((3, 0)),
        busco=np.array([]),
        pc_covariates=np.ones((3, 1)),
        n_eff=np.array([2.0]),
    )
    prep = _MODULE._load_prep_bundle(str(prep_path))

    assert prep["species_list"] == ["A", "B", "C"]
    assert prep["covariates"] is None
    assert prep["busco"] is None
    assert prep["n_eff"] == 2.0
    assert _MODULE._use_pc_fallback is package_use_pc_fallback
    assert _MODULE._permute_within_blocks is package_permute_within_blocks
    assert _MODULE._clade_permutation_indices is package_clade_permutation_indices
    assert _MODULE._resolve_solver_null_scheme is package_resolve_solver_null_scheme
    assert _MODULE._resolve_solver_null_binning is package_resolve_solver_null_binning
    assert _MODULE._is_response_null_scheme is package_is_response_null_scheme
    assert _MODULE._generate_solver_null_batch is package_generate_solver_null_batch
    assert (
        _MODULE._generate_solver_response_permutation_indices
        is package_generate_solver_response_permutation_indices
    )
    assert _MODULE._use_pc_fallback(prep, neff_threshold=3.0)
    assert not _MODULE._use_pc_fallback(prep, neff_threshold=1.0)

    assert (
        _MODULE._resolve_solver_null_scheme("phylo_matched", np.array([0.0, 1.0, 1.0]))
        == "liability"
    )
    assert (
        _MODULE._resolve_solver_null_scheme("phylo_matched", np.array([0.1, 0.3, 0.9]))
        == "rank_match"
    )
    assert _MODULE._resolve_solver_null_scheme("iid", prep["phenotype"]) == "iid"
    assert _MODULE._resolve_solver_null_binning("auto", "liability") == "matched"
    assert _MODULE._resolve_solver_null_binning("auto", "fixed_trait_clade") == "hybrid"
    assert _MODULE._resolve_solver_null_binning("auto", "iid") == "global"
    assert _MODULE._resolve_solver_null_binning("custom", "iid") == "custom"
    assert _MODULE._is_response_null_scheme("fixed_trait_clade")
    assert not _MODULE._is_response_null_scheme("iid")

    rng = np.random.default_rng(1)
    assert _MODULE._generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=0,
        lam_hat=0.0,
        clade_blocks=None,
        rng=rng,
    ).shape == (0, 3)
    iid = _MODULE._generate_solver_null_batch(
        prep=prep,
        resolved_scheme="iid",
        n_null=2,
        lam_hat=0.0,
        clade_blocks=None,
        rng=np.random.default_rng(2),
    )
    assert iid.shape == (2, 3)
    assert sorted(iid[0].tolist()) == sorted(prep["phenotype"].tolist())
    with pytest.raises(ValueError, match="solver null scheme"):
        _MODULE._generate_solver_null_batch(
            prep=prep,
            resolved_scheme="bad",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(3),
        )
    with pytest.raises(ValueError, match="species-tree"):
        _MODULE._generate_solver_null_batch(
            prep=prep,
            resolved_scheme="clade",
            n_null=1,
            lam_hat=0.0,
            clade_blocks=None,
            rng=np.random.default_rng(4),
        )

    empty_idx = _MODULE._generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=0,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(5),
    )
    assert empty_idx.shape == (0, 3)
    idx = _MODULE._generate_solver_response_permutation_indices(
        n_species=3,
        resolved_scheme="fixed_trait_clade",
        n_null=2,
        clade_blocks=[np.array([0, 1]), np.array([2])],
        rng=np.random.default_rng(6),
    )
    assert idx.shape == (2, 3)
    assert np.all(idx[:, 2] == 2)
    assert (
        _MODULE._generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="iid",
            n_null=2,
            clade_blocks=None,
            rng=np.random.default_rng(7),
        )
        is None
    )
    with pytest.raises(ValueError, match="fixed_trait_clade"):
        _MODULE._generate_solver_response_permutation_indices(
            n_species=3,
            resolved_scheme="fixed_trait_clade",
            n_null=1,
            clade_blocks=None,
            rng=np.random.default_rng(8),
        )

    assert _MODULE._presence_bin_id(-0.5, 4) == "p00"
    assert _MODULE._presence_bin_id(2.0, 4) == "p03"
    assert _MODULE._quantile_edges([np.nan, np.inf], 3) == [0.0, 1.0]
    assert _MODULE._edge_bin(np.nan, [0.0, 1.0]) == 0
    assert (
        _MODULE._select_solver_null_orthogroups_from_meta
        is package_select_solver_null_orthogroups_from_meta
    )
    assert (
        _MODULE._select_solver_null_orthogroups
        is package_select_solver_null_orthogroups
    )
    assert _MODULE._attach_solver_raw_p_metadata is package_attach_solver_raw_p_metadata
    assert (
        _MODULE._select_representatives_by_bin is package_select_representatives_by_bin
    )

    mode_meta, _ = _MODULE._build_solver_bin_metadata(
        {
            "OG1": (np.array([1, 0, 1]), np.array([2.0, 0.0, 1.0])),
            "OG2": (np.array([1, 1, 1]), np.array([1.0, 1.0, 1.0])),
        },
        {"OG1", "OG2"},
        presence_bins=2,
        copy_bins=2,
    )
    _MODULE._attach_solver_raw_p_metadata(
        mode_meta,
        pd.DataFrame(
            {
                "orthogroup_id": ["OG1", "OG1", "OG2"],
                "test_mode": ["presence", "copy_number", "other"],
                "wald_p": [0.2, 0.05, np.nan],
            }
        ),
    )
    assert mode_meta["presence_absence"]["OG1"]["observed_raw_p"] == 0.2
    assert mode_meta["copy_number"]["OG1"]["observed_raw_p"] == 0.05

    reps = _MODULE._select_representatives_by_bin(
        {
            "OG1": {"bin": "a", "valid_representative": True, "observed_raw_p": 0.9},
            "OG2": {"bin": "a", "valid_representative": True, "observed_raw_p": 0.01},
            "OG3": {"bin": "b", "valid_representative": False, "observed_raw_p": 0.9},
        },
        n_select=0,
        reps_per_bin=2,
        seed=1,
        min_raw_p=0.5,
    )
    assert reps == {"a": ["OG1", "OG2"]}

    assert (
        _MODULE._selected_predictor_fingerprint
        is package_selected_predictor_fingerprint
    )
    assert _MODULE._clade_blocks_payload is package_clade_blocks_payload
    fingerprint = _MODULE._selected_predictor_fingerprint(
        {"OG1": (np.array([1.0, 0.0]), np.array([2.0, 0.0]))},
        ["OG1", "MISSING", "OG1"],
    )
    assert isinstance(fingerprint, str)
    assert len(fingerprint) > 0
    assert _MODULE._clade_blocks_payload([np.array([1, 2]), np.array([3])]) == [
        [1, 2],
        [3],
    ]


def test_path_expansion_and_solver_null_chunk_helpers(tmp_path: Path):
    assert _MODULE._expand_paths is package_expand_paths
    assert _MODULE._solver_null_chunk_task_count is package_solver_null_chunk_task_count
    assert (
        _MODULE._task_belongs_to_solver_null_chunk
        is package_task_belongs_to_solver_null_chunk
    )
    assert _MODULE._validate_solver_null_chunk is package_validate_solver_null_chunk

    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("x\n1\n")
    second.write_text("x\n2\n")

    expanded = _MODULE._expand_paths(
        [str(tmp_path / "*.csv"), str(first), str(tmp_path / "missing.csv")]
    )
    assert expanded == [first, second]

    assert _MODULE._solver_null_chunk_task_count(10, 3, 0) == 4
    assert _MODULE._solver_null_chunk_task_count(10, 3, 2) == 3
    assert _MODULE._solver_null_chunk_task_count(2, 5, 3) == 0
    assert _MODULE._task_belongs_to_solver_null_chunk(8, 3, 2) is True
    assert _MODULE._task_belongs_to_solver_null_chunk(8, 3, 1) is False
    with pytest.raises(ValueError, match="chunk-index"):
        _MODULE._validate_solver_null_chunk(3, 3)


def test_collect_solver_null_pools_global_records_errors_without_swallowing():
    assert _MODULE._package_build_solver_state is package_build_solver_state
    assert _MODULE._package_iter_solver_null_tasks is package_iter_solver_null_tasks
    assert _MODULE._package_solver_null_tasks is package_solver_null_tasks
    assert _MODULE._package_solver_null_task_count is package_solver_null_task_count
    assert _MODULE._solver_null_pool_container is package_solver_null_pool_container
    assert (
        _MODULE._selected_solver_og_count_for_mode
        is package_selected_solver_og_count_for_mode
    )
    assert (
        _MODULE._package_collect_solver_null_pools is package_collect_solver_null_pools
    )

    tasks = [
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "og_id": "OG1",
            "perm_index": 0,
        },
        {"mode": "copy_number", "bin_id": "global", "og_id": "OG1", "perm_index": 0},
        {
            "mode": "presence_absence",
            "bin_id": "global",
            "og_id": "OG2",
            "perm_index": 1,
        },
        {"mode": "copy_number", "bin_id": "global", "og_id": "BAD", "perm_index": 1},
    ]

    def solve_task(task):
        if task["og_id"] == "BAD":
            raise RuntimeError("failed")
        if task["og_id"] == "OG2":
            return np.nan
        return 1.0 if task["mode"] == "presence_absence" else -2.0

    with pytest.warns(RuntimeWarning, match="test failure; emitting NaN"):
        pools, errors = _MODULE._collect_solver_null_pools(
            tasks=tasks,
            resolved_binning="global",
            solve_task=solve_task,
            total_tasks=len(tasks),
            progress_started_at=0.0,
            failure_message="test failure",
            progress_every=0,
        )

    assert pools == {"presence_absence": [1.0], "copy_number": [-2.0]}
    assert errors == Counter({"copy_number:RuntimeError": 1})


def test_collect_solver_null_pools_matched_keeps_mode_and_bin_pools():
    tasks = [
        {"mode": "presence_absence", "bin_id": "p00", "og_id": "OG1", "perm_index": 0},
        {"mode": "presence_absence", "bin_id": "p00", "og_id": "OG2", "perm_index": 0},
        {"mode": "copy_number", "bin_id": "m00_z00", "og_id": "OG3", "perm_index": 0},
    ]

    pools, errors = _MODULE._collect_solver_null_pools(
        tasks=tasks,
        resolved_binning="matched",
        solve_task=lambda task: len(task["og_id"]),
        total_tasks=len(tasks),
        progress_started_at=0.0,
        failure_message="unused",
        progress_every=0,
    )

    assert pools == {
        "presence_absence": {"p00": [3.0, 3.0]},
        "copy_number": {"m00_z00": [3.0]},
    }
    assert errors == Counter()


def test_bh_fdr_matches_known_example():
    p = np.array([0.01, 0.03, 0.04], dtype=float)
    out = bh_fdr(p)
    expected = np.array([0.03, 0.04, 0.04], dtype=float)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)


def test_bh_fdr_preserves_nan_and_monotone_order():
    p = np.array([0.2, np.nan, 0.01, 0.04], dtype=float)
    out = bh_fdr(p)

    assert np.isnan(out[1])
    assert np.all((out[[0, 2, 3]] >= 0.0) & (out[[0, 2, 3]] <= 1.0))

    finite_in = p[np.isfinite(p)]
    finite_out = out[np.isfinite(out)]
    order = np.argsort(finite_in)
    assert np.all(np.diff(finite_out[order]) >= -1e-12)


def test_bh_fdr_marks_out_of_range_p_values_invalid():
    p = np.array([-0.1, 0.01, 0.5, 1.2, np.nan], dtype=float)
    out = bh_fdr(p)
    expected_valid = multipletests(np.array([0.01, 0.5], dtype=float), method="fdr_bh")[
        1
    ]

    assert np.isnan(out[0])
    assert np.isnan(out[3])
    assert np.isnan(out[4])
    np.testing.assert_allclose(out[[1, 2]], expected_valid, rtol=0, atol=1e-12)


def test_rank_top_candidates_breaks_calibrated_p_ties_by_abs_z():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["LOW", "HIGH", "MID"],
            "test_mode": ["presence_absence", "presence_absence", "copy_number"],
            "p_val_calibrated": [1e-4, 1e-4, 1e-3],
            "z_score": [2.0, -9.0, 5.0],
        }
    )

    out = rank_top_candidates(df, top_n=1)

    assert out["orthogroup_id"].tolist() == ["HIGH"]


def test_rank_top_candidates_excludes_not_testable_rows():
    df = pd.DataFrame(
        {
            "orthogroup_id": ["CONST", "HIT"],
            "test_mode": ["presence_absence", "presence_absence"],
            "p_val_calibrated": [0.0, 0.05],
            "z_score": [0.0, 2.0],
            "testable": [False, True],
        }
    )

    out = rank_top_candidates(df, top_n=2)

    assert out["orthogroup_id"].tolist() == ["HIT"]


@settings(max_examples=100, deadline=None)
@given(
    z_scores=st.lists(
        st.floats(
            allow_nan=False, allow_infinity=False, min_value=-100.0, max_value=100.0
        ),
        min_size=1,
        max_size=100,
    )
)
def test_rank_top_candidates_orders_empirical_floor_ties_by_abs_z(z_scores):
    df = pd.DataFrame(
        {
            "orthogroup_id": [f"OG{i:04d}" for i in range(len(z_scores))],
            "test_mode": ["presence_absence"] * len(z_scores),
            "p_val_calibrated": [1e-4] * len(z_scores),
            "z_score": z_scores,
        }
    )

    out = rank_top_candidates(df, top_n=len(df))

    ranked_abs_z = out["z_score"].abs().to_numpy()
    assert np.all(np.diff(ranked_abs_z) <= 1e-12)


def test_uniform_ks_reports_distance_and_sample_size():
    stats = uniform_ks(np.array([0.25, 0.5, 0.75], dtype=float))

    assert stats["ks_n"] == 3
    assert 0.0 <= stats["ks_d"] <= 1.0
    assert 0.0 <= stats["ks_p"] <= 1.0


def test_lambda_gc_tail90_reports_finite_positive_tail_value():
    chi2_vals = np.array([0.1, 0.2, 1.0, 4.0, 9.0], dtype=float)
    value = lambda_gc_tail90_from_chi2(chi2_vals)
    expected = np.quantile(chi2_vals, 0.9) / stats.chi2.ppf(0.9, 1)

    assert np.isfinite(value)
    assert value > 0
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)


def test_lambda_gc_from_z_ignores_non_finite_values():
    z = np.array([1.0, np.nan, 2.0, np.inf], dtype=float)
    expected = np.median(np.array([1.0, 4.0])) / _MODULE._CHI2_MEDIAN_1DF

    np.testing.assert_allclose(lambda_gc_from_z(z), expected, rtol=0, atol=1e-12)
    assert np.isnan(lambda_gc_from_z(np.array([np.nan, np.inf], dtype=float)))


def test_selected_predictor_fingerprint_changes_when_values_change():
    predictor_map = {
        "OG1": (np.array([1.0, 0.0]), np.array([2.0, 0.0])),
        "OG2": (np.array([0.0, 1.0]), np.array([0.0, 3.0])),
    }
    changed = {
        "OG1": (np.array([1.0, 0.0]), np.array([2.0, 1.0])),
        "OG2": predictor_map["OG2"],
    }

    original_hash = _MODULE._selected_predictor_fingerprint(
        predictor_map, ["OG1", "OG2"]
    )
    changed_hash = _MODULE._selected_predictor_fingerprint(changed, ["OG1", "OG2"])

    assert original_hash != changed_hash


def test_calibration_output_helpers_normalize_modes_and_inputs():
    assert _MODULE._ensure_test_mode_column is package_ensure_test_mode_column
    assert _MODULE._calibration_input_paths is package_calibration_input_paths
    assert _MODULE._solver_fit_input_paths is package_solver_fit_input_paths

    no_mode = pd.DataFrame({"orthogroup_id": ["OG1"]})
    from_test = pd.DataFrame({"orthogroup_id": ["OG2"], "test": ["copy_number"]})

    assert _MODULE._ensure_test_mode_column(no_mode)["test_mode"].tolist() == [
        "presence_absence"
    ]
    assert _MODULE._ensure_test_mode_column(from_test)["test_mode"].tolist() == [
        "copy_number"
    ]

    args = Namespace(
        genome_wide="gw.csv",
        prep_npz="prep.npz",
        count_matrix=None,
        gene_tree_list=None,
        gene_tree_glob="trees/*.nwk",
        solver_null_input=["null0.csv", "null1.csv"],
    )
    assert _MODULE._calibration_input_paths(args) == [
        "gw.csv",
        "prep.npz",
        "trees/*.nwk",
        "null0.csv",
        "null1.csv",
    ]

    args.count_matrix = "counts.tsv"
    assert _MODULE._solver_fit_input_paths(args) == [
        "gw.csv",
        "prep.npz",
        "counts.tsv",
    ]


def test_add_calibration_diagnostics_adds_qc_columns_and_payload_metrics():
    assert _MODULE._add_calibration_diagnostics is package_add_calibration_diagnostics

    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2", "OG3"],
            "test_mode": ["presence_absence", "presence_absence", "copy_number"],
            "wald_p": [0.2, 0.05, 0.4],
            "p_val_calibrated": [0.3, 0.1, 0.5],
            "z_score": [0.5, 2.0, -0.2],
        }
    )
    mode_payload = {"presence_absence": {}, "copy_number": {}}

    out = _MODULE._add_calibration_diagnostics(
        df,
        mode_payload,
        {"presence_absence": 1.2, "copy_number": 0.8},
        {"presence_absence": 1.0, "copy_number": 0.7},
    )

    for col in [
        "p_value_raw",
        "p_value_calibrated",
        "lambda_gc_raw",
        "lambda_gc_calibrated",
        "ks_d_raw",
        "ks_d_calibrated",
        "lambda_gc_90_raw",
        "lambda_gc_90_calibrated",
    ]:
        assert col in out.columns
    assert out["p_value_raw"].tolist() == [0.2, 0.05, 0.4]
    assert mode_payload["presence_absence"]["ks_n_raw"] == 2
    assert np.isfinite(mode_payload["presence_absence"]["lambda_gc_90_calibrated"])


def test_build_calibrator_and_null_archive_payloads_for_backends():
    assert _MODULE._build_calibrator_payload is package_build_calibrator_payload
    assert _MODULE._null_archive_payload is package_null_archive_payload

    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    param_args = Namespace(
        calibration_backend="parametric",
        rho_blend=0.1,
        auto_rho=False,
        n_null=50,
        null_batch_size=10,
        null_mode="pagel",
    )
    mode_payload = {
        "presence_absence": {"mode": "isotonic"},
        "_meta": {"n_null": 40, "null_batch_size": 5, "null_modes": ["iid"]},
        "_parquet": {"presence_absence": "nulls.parquet"},
    }

    cal_payload, parquet_map = _MODULE._build_calibrator_payload(
        args=param_args, prep=prep, mode_payload=mode_payload, lam_hat=0.25
    )
    archive = _MODULE._null_archive_payload(
        args=param_args, prep=prep, cal_payload=cal_payload, parquet_map=parquet_map
    )

    assert cal_payload["diagnostic_only"] is True
    assert cal_payload["presence"] == {"mode": "isotonic"}
    assert cal_payload["n_null"] == 40
    assert archive["n_null"] == 50
    assert archive["null_modes"] == ["iid"]
    assert archive["parquet"] == {"presence_absence": "nulls.parquet"}

    solver_args = Namespace(
        calibration_backend="solver_permutation",
        rho_blend=0.2,
        auto_rho=True,
        solver_null_ogs=3,
        solver_null_perms=7,
        solver_null_scheme="fixed_trait_clade",
        solver_null_binning="matched",
        solver_presence_bins=4,
        solver_copy_bins=5,
        solver_reps_per_bin=2,
        solver_representative_min_raw_p=0.1,
        n_null=999,
        null_batch_size=999,
    )
    solver_payload, solver_parquet = _MODULE._build_calibrator_payload(
        args=solver_args,
        prep=prep,
        mode_payload={"copy_number": {"mode": "empirical"}},
        lam_hat=0.5,
    )
    solver_archive = _MODULE._null_archive_payload(
        args=solver_args,
        prep=prep,
        cal_payload=solver_payload,
        parquet_map=solver_parquet,
    )

    assert solver_payload["diagnostic_only"] is False
    assert solver_payload["copynumber"] == {"mode": "empirical"}
    assert solver_payload["solver_null_perms"] == 7
    assert solver_archive["n_null"] is None
    assert solver_archive["solver_null_scheme"] == "fixed_trait_clade"


def test_auto_rho_validation_and_output_artifact_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    assert _MODULE._calibration_output_paths is package_calibration_output_paths
    assert _MODULE._read_result_table is package_read_result_table
    assert _MODULE._write_calibration_artifacts is package_write_calibration_artifacts
    assert _MODULE._apply_auto_rho is package_apply_auto_rho
    assert (
        _MODULE._validate_solver_permutation_args
        is package_validate_solver_permutation_args
    )

    args = Namespace(
        auto_rho=True,
        solver_meta=str(tmp_path / "solver_meta.json"),
        rho_blend=0.0,
        neff_threshold=12.0,
    )
    Path(args.solver_meta).write_text(json.dumps({"rho_blend": 0.35}))
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 0.35
    assert "read rho=0.3500" in capsys.readouterr().out

    args.solver_meta = str(tmp_path / "missing.json")
    monkeypatch.setattr(
        package_calibrate_config, "find_optimal_rho", lambda *a, **k: 0.97
    )
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 1.0

    args.auto_rho = False
    args.rho_blend = 0.12
    _MODULE._apply_auto_rho(args, {"phylo_cov": np.eye(3)})
    assert args.rho_blend == 0.12

    valid = Namespace(
        gene_tree_glob=None,
        gene_tree_list=None,
        count_matrix="counts.tsv",
        solver_null_perms=1,
    )
    _MODULE._validate_solver_permutation_args(valid)
    with pytest.raises(ValueError, match="requires --gene-tree"):
        _MODULE._validate_solver_permutation_args(
            Namespace(
                gene_tree_glob=None,
                gene_tree_list=None,
                count_matrix=None,
                solver_null_perms=1,
            )
        )
    with pytest.raises(ValueError, match="must be > 0"):
        _MODULE._validate_solver_permutation_args(
            Namespace(
                gene_tree_glob="*.nwk",
                gene_tree_list=None,
                count_matrix=None,
                solver_null_perms=0,
            )
        )

    out_prefix = str(tmp_path / "cal")
    paths = _MODULE._calibration_output_paths(out_prefix)
    assert paths["genome_wide"] == tmp_path / "cal_genome_wide_stats.csv"
    assert paths["null_archive"] == out_prefix + "_null_z.npy"

    artifact_args = Namespace(
        out_prefix=out_prefix,
        calibration_backend="parametric",
        rho_blend=0.2,
        auto_rho=False,
        n_null=5,
        null_batch_size=2,
        null_mode="iid",
    )
    prep = {"phenotype": np.array([1.0, 0.0]), "n_eff": 2.0}
    df = pd.DataFrame({"orthogroup_id": ["OG1"], "p_val_calibrated": [0.5]})
    top = df.copy()
    mode_payload = {
        "presence_absence": {"mode": "empirical"},
        "_meta": {"n_null": 5, "null_batch_size": 2, "null_modes": ["iid"]},
        "_parquet": {"presence_absence": None},
    }
    paths, cal_payload, parquet_map = _MODULE._write_calibration_artifacts(
        args=artifact_args,
        prep=prep,
        df=df,
        top=top,
        mode_payload=mode_payload,
        lam_hat=0.1,
    )
    assert Path(paths["genome_wide"]).exists()
    assert Path(paths["top_candidates"]).exists()
    assert Path(paths["calibrator"]).exists()
    assert Path(paths["null_archive"]).exists()
    assert cal_payload["diagnostic_only"] is True
    assert parquet_map == {"presence_absence": None}
