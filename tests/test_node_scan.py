import numpy as np
import dendropy
import pandas as pd
from hypothesis import assume, given, settings, strategies as st
import pytest

import orthoglmm.node_scan as node_scan_mod
from orthoglmm.node_scan_data import load_gene_tree_carriers
from orthoglmm.node_scan import (
    NodeCandidate,
    NodeScanConfig,
    _raw_abs_score,
    _permute_candidate_matrix,
    build_node_candidates,
    iter_gene_tree_paths,
    jax_ridge_screen_nodes,
    normalize_species_label,
    prune_redundant_candidates,
    run_node_scan,
    run_node_scan_apply_shards,
    run_node_scan_fit_shard,
    run_node_scan_null_shard,
    scan_gene_tree,
    select_candidate_subset,
    select_candidates_with_screen,
)


def _tree(data: str) -> dendropy.Tree:
    return dendropy.Tree.get(
        data=data,
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        suppress_leaf_node_taxa=True,
        rooting="force-rooted",
    )


def test_node_scan_path_label_and_raw_score_helpers(tmp_path):
    first = tmp_path / "OG1_tree.txt"
    second = tmp_path / "OG2_tree.txt"
    first.write_text("(A:1);", encoding="utf-8")
    second.write_text("(B:1);", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    assert iter_gene_tree_paths(list_file=str(tree_list)) == [second, first]
    assert iter_gene_tree_paths(glob_expr=str(tmp_path / "OG*_tree.txt")) == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="gene_tree"):
        iter_gene_tree_paths()

    assert normalize_species_label(" A_a|gene1 ") == "A_a"
    assert normalize_species_label("single|gene1") == "single"
    assert normalize_species_label("B_b_g12.t2") == "B_b"
    assert _raw_abs_score(np.array([1, 0]), np.array([1, 1], dtype=bool)) == 0.0


def test_load_gene_tree_carriers_subsets_trait_covariates_and_weights(tmp_path):
    tree_path = tmp_path / "OG1_tree.txt"
    tree_path.write_text("(A:0.1,C:0.2);", encoding="utf-8")
    prep = {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([1.0, 0.0, 2.0]),
        "phylo_cov": np.arange(9, dtype=float).reshape(3, 3),
        "busco": np.array([0.9, 0.8, 0.7]),
        "covariates": np.array([[1.0], [2.0], [3.0]]),
        "bridge_weights": np.array([1.5, 1.0, 0.5]),
    }

    carriers = load_gene_tree_carriers(tree_path, prep)

    assert carriers.og_id == "OG1"
    np.testing.assert_array_equal(carriers.carrier_indices, np.array([0, 2]))
    assert carriers.carrier_species == ["A", "C"]
    np.testing.assert_allclose(carriers.y_subset, [1.0, 2.0])
    np.testing.assert_allclose(carriers.phylo_subset, [[0.0, 2.0], [6.0, 8.0]])
    np.testing.assert_allclose(carriers.covariates, [[0.9, 1.0], [0.7, 3.0]])
    np.testing.assert_allclose(carriers.weights, [1.5, 0.5])


def test_node_scan_matches_species_prefixed_prokaryote_leaf_labels(tmp_path):
    tree_path = tmp_path / "OGbacteria.tree"
    tree_path.write_text(
        "((A_a_NZ001.1_1:0.1,B_b_NZ002.1_1:0.1,C_c_NZ003.1_1:0.1):0.2,"
        "(D_d_NZ004.1_1:0.1,E_e_NZ005.1_1:0.1,F_f_NZ006.1_1:0.1):0.2,"
        "(G_g_NZ007.1_1:0.1,H_h_NZ008.1_1:0.1):0.2);",
        encoding="utf-8",
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text(
        "((A_a:1,B_b:1,C_c:1),(D_d:1,E_e:1,F_f:1),(G_g:1,H_h:1));",
        encoding="utf-8",
    )
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"]
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(len(species), dtype=float),
    }

    summary, nodes, _steps = scan_gene_tree(
        tree_path,
        prep,
        species_tree,
        NodeScanConfig(
            min_clade_size=2,
            min_out_size=2,
            min_total_positives=2,
            node_null_perms=1,
            node_prune_similarity=1.0,
            neff_threshold=999.0,
            run_stepwise=False,
        ),
    )

    assert summary["status"] == "ok"
    assert summary["n_carriers"] == 8
    assert nodes


def test_build_node_candidates_allows_perfect_separation():
    gene_tree = _tree(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1));"
    )
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f"]
    y = np.array([1, 1, 1, 0, 0, 0], dtype=float)
    config = NodeScanConfig(min_clade_size=2, min_out_size=2, min_total_positives=2)

    candidates = build_node_candidates(gene_tree, species, y, config)

    assert any(
        c.n_in == 3 and c.n_out == 3 and np.all(y[c.mask] == 1) for c in candidates
    )


def test_prune_redundant_candidates_keeps_highest_raw_score():
    y = np.array([1, 1, 1, 0, 0], dtype=float)
    strong = NodeCandidate(
        1, ("A", "B", "C"), np.array([1, 1, 1, 0, 0], dtype=bool), 3, 2
    )
    weak = NodeCandidate(2, ("A", "B"), np.array([1, 1, 0, 0, 0], dtype=bool), 2, 3)
    other = NodeCandidate(3, ("D", "E"), np.array([0, 0, 0, 1, 1], dtype=bool), 2, 3)

    pruned = prune_redundant_candidates([weak, strong, other], y, similarity=0.8)

    assert [c.node_id for c in pruned] == [1, 3]


def test_prefilter_topk_selects_highest_raw_score_before_solver():
    y = np.array([1, 1, 1, 0, 0, 0], dtype=float)
    strong = NodeCandidate(
        1, ("A", "B", "C"), np.array([1, 1, 1, 0, 0, 0], dtype=bool), 3, 3
    )
    weak = NodeCandidate(
        2, ("A", "D", "E"), np.array([1, 0, 0, 1, 1, 0], dtype=bool), 3, 3
    )
    config = NodeScanConfig(node_prefilter_topk=1, node_prune_similarity=1.0)

    selected = select_candidate_subset([weak, strong], y, config)

    assert [c.node_id for c in selected] == [1]


def test_select_candidates_with_none_backend_reports_screen_metadata():
    y = np.array([1, 1, 0, 0], dtype=float)
    first = NodeCandidate(1, ("A", "B"), np.array([1, 1, 0, 0], dtype=bool), 2, 2)
    second = NodeCandidate(2, ("C", "D"), np.array([0, 0, 1, 1], dtype=bool), 2, 2)
    config = NodeScanConfig(node_screen_backend="none", node_prune_similarity=1.0)

    selected, meta, n_screened = select_candidates_with_screen(
        [first, second], y, config
    )

    assert [cand.node_id for cand in selected] == [1, 2]
    assert n_screened == 2
    assert meta[1]["screen_rank"] == 1
    assert meta[2]["screen_rank"] == 2
    assert meta[1]["screen_selected"] is True
    assert np.isnan(meta[1]["screen_beta"])


def test_select_candidates_with_screen_rejects_unknown_backend():
    y = np.array([1, 1, 0, 0], dtype=float)
    candidate = NodeCandidate(
        1, ("A", "B"), np.array([1, 1, 0, 0], dtype=bool), 2, 2
    )
    config = NodeScanConfig(node_screen_backend="bad-backend")

    with pytest.raises(ValueError, match="Unsupported node_screen_backend"):
        select_candidates_with_screen([candidate], y, config)


def _numpy_ridge_screen(
    z_matrix: np.ndarray, y: np.ndarray, ridge_lambda: float, steps: int
):
    z = np.asarray(z_matrix, dtype=float)
    y_col = np.asarray(y, dtype=float)[:, None]
    b0 = np.zeros(z.shape[1], dtype=float)
    b1 = np.zeros(z.shape[1], dtype=float)
    for _ in range(steps):
        eta = np.clip(b0[None, :] + z * b1[None, :], -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-8, 0.25)
        r = y_col - p
        h00 = np.sum(w, axis=0)
        h01 = np.sum(w * z, axis=0)
        h11 = np.sum(w * z * z, axis=0) + ridge_lambda
        g0 = np.sum(r, axis=0)
        g1 = np.sum(r * z, axis=0) - ridge_lambda * b1
        det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
        b0 += (h11 * g0 - h01 * g1) / det
        b1 += (-h01 * g0 + h00 * g1) / det
    eta = np.clip(b0[None, :] + z * b1[None, :], -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(p * (1.0 - p), 1e-8, 0.25)
    h00 = np.sum(w, axis=0)
    h01 = np.sum(w * z, axis=0)
    h11 = np.sum(w * z * z, axis=0) + ridge_lambda
    det = np.maximum(h00 * h11 - h01 * h01, 1e-12)
    se = np.sqrt(np.maximum(h00 / det, 1e-12))
    return b1, se, b1 / se


def test_jax_ridge_screen_matches_independent_numpy_irls():
    y = np.array([1, 1, 0, 0, 1, 0], dtype=float)
    z = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    config = NodeScanConfig(
        node_screen_ridge_lambda=0.7, node_screen_irls_steps=5, node_screen_pad_nodes=4
    )

    beta, se, z_score = jax_ridge_screen_nodes(z, y, config)
    exp_beta, exp_se, exp_z = _numpy_ridge_screen(z, y, ridge_lambda=0.7, steps=5)

    np.testing.assert_allclose(beta, exp_beta, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(se, exp_se, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(z_score, exp_z, rtol=1e-9, atol=1e-9)


def test_jax_ridge_screen_auto_expands_too_small_pad_width():
    y = np.array([1, 1, 0, 0, 1, 0], dtype=float)
    z = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 0, 1],
        ],
        dtype=float,
    )
    config = NodeScanConfig(
        node_screen_ridge_lambda=0.7,
        node_screen_irls_steps=5,
        node_screen_pad_nodes=2,
    )

    beta, se, z_score = jax_ridge_screen_nodes(z, y, config)
    exp_beta, exp_se, exp_z = _numpy_ridge_screen(z, y, ridge_lambda=0.7, steps=5)

    np.testing.assert_allclose(beta, exp_beta, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(se, exp_se, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(z_score, exp_z, rtol=1e-9, atol=1e-9)


def test_fit_node_membership_forwards_solver_controls(monkeypatch):
    captured = {}

    def fake_solve_glmm_robust(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        opts = kwargs["options"]
        captured["options"] = opts
        return {
            "z_beta": 1.2,
            "beta": 0.4,
            "se_beta": 0.3,
            "wald_p": 0.2,
            "converged": True,
            "solver_method": "ridge",
            "solver_condition": "backend_ridge",
            "n_eff": np.nan,
        }

    import orthoglmm.solver_robust as solver_robust

    monkeypatch.setattr(solver_robust, "solve_glmm_robust", fake_solve_glmm_robust)
    config = NodeScanConfig(
        node_solver_backend="ridge",
        node_use_firth=False,
        node_pql_iterations=2,
        node_solver_maxiter=123,
        node_max_pql_dim=321,
        ridge_lambda=0.07,
        focal_ridge_lambda=0.008,
        neff_threshold=22.0,
        rho_blend=0.1,
        pad_length=16,
    )

    out = node_scan_mod.fit_node_membership(
        np.array([0, 1, 1, 0], dtype=float),
        np.array([0, 1, 1, 0], dtype=float),
        np.eye(4),
        covariates=None,
        weights=None,
        config=config,
    )

    assert out["solver_condition"] == "backend_ridge"
    assert captured["kwargs"]["solver_backend"] == "ridge"
    assert captured["kwargs"]["pad_to_n"] == 16
    assert captured["kwargs"]["neff_threshold"] == 22.0
    assert captured["kwargs"]["rho_blend"] == 0.1
    assert captured["options"].use_firth is False
    assert captured["options"].pql_iterations == 2
    assert captured["options"].maxiter == 123
    assert captured["options"].max_pql_dim == 321
    assert captured["options"].solver_backend == "ridge"


@settings(max_examples=30, deadline=None)
@given(st.data())
def test_jax_ridge_screen_property_matches_independent_numpy_irls(data):
    n_species = data.draw(st.integers(min_value=3, max_value=12))
    n_nodes = data.draw(st.integers(min_value=1, max_value=6))
    y = np.array(
        data.draw(
            st.lists(
                st.integers(min_value=0, max_value=1),
                min_size=n_species,
                max_size=n_species,
            )
        ),
        dtype=float,
    )
    assume(np.unique(y).size == 2)
    z = np.array(
        data.draw(
            st.lists(
                st.lists(
                    st.integers(min_value=0, max_value=1),
                    min_size=n_nodes,
                    max_size=n_nodes,
                ),
                min_size=n_species,
                max_size=n_species,
            )
        ),
        dtype=float,
    )
    assume(np.all(np.sum(z, axis=0) > 0))
    assume(np.all(np.sum(1.0 - z, axis=0) > 0))
    ridge_lambda = data.draw(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.05, max_value=5.0)
    )
    steps = data.draw(st.integers(min_value=1, max_value=8))
    pad_nodes = data.draw(st.integers(min_value=n_nodes, max_value=n_nodes + 4))
    config = NodeScanConfig(
        node_screen_ridge_lambda=ridge_lambda,
        node_screen_irls_steps=steps,
        node_screen_pad_nodes=pad_nodes,
    )

    beta, se, z_score = jax_ridge_screen_nodes(z, y, config)
    exp_beta, exp_se, exp_z = _numpy_ridge_screen(
        z, y, ridge_lambda=ridge_lambda, steps=steps
    )

    np.testing.assert_allclose(beta, exp_beta, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(se, exp_se, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(z_score, exp_z, rtol=1e-8, atol=1e-8)


def test_row_shuffle_null_permutates_whole_membership_matrix_by_block():
    z = np.array(
        [
            [1, 0],
            [1, 0],
            [0, 1],
            [0, 1],
        ],
        dtype=float,
    )
    rng = np.random.default_rng(4)

    out = _permute_candidate_matrix(z, [[0, 1], [2, 3]], rng)

    assert sorted(map(tuple, out[:2])) == sorted(map(tuple, z[:2]))
    assert sorted(map(tuple, out[2:])) == sorted(map(tuple, z[2:]))


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_row_shuffle_null_property_preserves_block_row_multisets(data):
    n_rows = data.draw(st.integers(min_value=2, max_value=20))
    n_cols = data.draw(st.integers(min_value=1, max_value=8))
    flat = data.draw(
        st.lists(
            st.integers(min_value=0, max_value=1),
            min_size=n_rows * n_cols,
            max_size=n_rows * n_cols,
        )
    )
    z = np.array(flat, dtype=float).reshape(n_rows, n_cols)
    block_sizes = []
    remaining = n_rows
    while remaining > 0:
        size = data.draw(st.integers(min_value=1, max_value=remaining))
        block_sizes.append(size)
        remaining -= size
    blocks = []
    start = 0
    for size in block_sizes:
        blocks.append(list(range(start, start + size)))
        start += size

    out = _permute_candidate_matrix(z, blocks, np.random.default_rng(123))

    np.testing.assert_array_equal(out.shape, z.shape)
    for block in blocks:
        assert sorted(map(tuple, out[block])) == sorted(map(tuple, z[block]))


def test_scan_gene_tree_outputs_finite_scan_p_for_known_node(tmp_path):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"]
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(len(species), dtype=float),
    }
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_null_perms=2,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=10,
    )

    summary, nodes, steps = scan_gene_tree(tree_path, prep, species_tree, config)

    assert summary["status"] == "ok"
    assert np.isfinite(summary["p_scan"])
    assert summary["n_nodes_tested"] >= 1
    assert nodes
    assert "screen_z" in nodes[0]
    assert steps == []


def test_primary_null_replays_screen_on_full_eligible_node_set(tmp_path, monkeypatch):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"]
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(len(species), dtype=float),
    }
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=1,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=31,
    )
    calls = []
    real_null_max_stats = node_scan_mod._null_max_stats

    def spy_null_max_stats(**kwargs):
        calls.append(len(kwargs["candidates"]))
        return real_null_max_stats(**kwargs)

    monkeypatch.setattr(node_scan_mod, "_null_max_stats", spy_null_max_stats)
    summary, _nodes, _steps = node_scan_mod.scan_gene_tree(
        tree_path, prep, species_tree, config
    )

    assert summary["n_nodes_eligible"] > summary["n_nodes_tested"]
    assert calls[0] == summary["n_nodes_eligible"]


def test_stepwise_null_replays_screen_on_full_disjoint_node_set(tmp_path, monkeypatch):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"]
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(len(species), dtype=float),
    }
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=1,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=True,
        stepwise_alpha=1.0,
        max_origins=2,
        seed=32,
    )
    calls = []
    real_null_max_stats = node_scan_mod._null_max_stats

    def spy_null_max_stats(**kwargs):
        calls.append(len(kwargs["candidates"]))
        return real_null_max_stats(**kwargs)

    monkeypatch.setattr(node_scan_mod, "_null_max_stats", spy_null_max_stats)
    _summary, _nodes, steps = node_scan_mod.scan_gene_tree(
        tree_path, prep, species_tree, config
    )

    assert steps
    assert len(calls) == 2
    assert calls[1] > steps[0]["n_remaining_nodes"]


def test_jax_screen_all_nodes_matches_no_screen_observed_stat(tmp_path):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"]
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(len(species), dtype=float),
    }
    base = dict(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_null_perms=0,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=10,
    )

    no_screen, _nodes0, _steps0 = scan_gene_tree(
        tree_path,
        prep,
        species_tree,
        NodeScanConfig(**base, node_screen_backend="none"),
    )
    jax_screen, _nodes1, _steps1 = scan_gene_tree(
        tree_path,
        prep,
        species_tree,
        NodeScanConfig(**base, node_screen_backend="jax-ridge", node_screen_topk=0),
    )

    assert jax_screen["best_node_id"] == no_screen["best_node_id"]
    np.testing.assert_allclose(
        jax_screen["t_obs"], no_screen["t_obs"], rtol=0, atol=1e-12
    )


def test_node_scan_null_shard_apply_matches_full_primary_scan(tmp_path):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(str(tree_path) + "\n")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = np.array(
        ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"], dtype=object
    )
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=4,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=12,
    )

    full = run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "full",
        config=config,
    )
    shard0 = run_node_scan_fit_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "shard0",
        shard_index=0,
        n_shards=2,
        config=config,
    )
    shard1 = run_node_scan_fit_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "shard1",
        shard_index=1,
        n_shards=2,
        config=config,
    )
    applied = run_node_scan_apply_shards(
        observed_summary=shard0["summary"],
        node_null_inputs=[shard0["nulls"], shard1["nulls"]],
        out_prefix=tmp_path / "applied",
    )

    full_p = pd.read_csv(full["summary"])["p_scan"].iloc[0]
    applied_p = pd.read_csv(applied["summary"])["p_scan"].iloc[0]
    np.testing.assert_allclose(applied_p, full_p, rtol=0, atol=1e-12)


def test_node_scan_null_only_shards_match_fit_shard_nulls(tmp_path):
    tree_path = tmp_path / "OG0001_tree.txt"
    tree_path.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(str(tree_path) + "\n")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = np.array(
        ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"], dtype=object
    )
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=4,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=17,
    )

    observed = run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "observed",
        config=NodeScanConfig(**{**config.__dict__, "node_null_perms": 0}),
    )
    fit = run_node_scan_fit_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "fit0",
        shard_index=0,
        n_shards=2,
        config=config,
    )
    null_only = run_node_scan_null_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "null0",
        shard_index=0,
        n_shards=2,
        config=config,
    )
    fit_nulls = pd.read_csv(fit["nulls"])[["orthogroup_id", "perm_index", "t_null"]]
    null_only_nulls = pd.read_csv(null_only["nulls"])[
        ["orthogroup_id", "perm_index", "t_null"]
    ]

    pd.testing.assert_frame_equal(null_only_nulls, fit_nulls)
    applied = run_node_scan_apply_shards(
        observed_summary=observed["summary"],
        node_null_inputs=[null_only["nulls"]],
        out_prefix=tmp_path / "applied_null_only",
    )
    applied_df = pd.read_csv(applied["summary"])
    assert applied_df["null_perms"].iloc[0] == 2
    assert np.isfinite(applied_df["p_scan"].iloc[0])


def test_node_scan_parallel_null_only_keeps_all_worker_rows(tmp_path):
    valid_tree = tmp_path / "OG0001_tree.txt"
    valid_tree.write_text(
        "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    )
    invalid_tree = tmp_path / "OG0002_tree.txt"
    invalid_tree.write_text("(A_a_g1.t1,B_b_g1.t1);")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{valid_tree}\n{invalid_tree}\n")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = np.array(
        ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"], dtype=object
    )
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=4,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=19,
    )

    sequential = run_node_scan_null_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "null_seq",
        shard_index=0,
        n_shards=2,
        config=config,
        workers=1,
    )
    parallel = run_node_scan_null_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "null_par",
        shard_index=0,
        n_shards=2,
        config=config,
        workers=2,
        worker_threads=1,
    )
    sequential_nulls = pd.read_csv(sequential["nulls"])[
        ["orthogroup_id", "perm_index", "t_null"]
    ]
    parallel_nulls = pd.read_csv(parallel["nulls"])[
        ["orthogroup_id", "perm_index", "t_null"]
    ]

    assert len(parallel_nulls) == 2
    pd.testing.assert_frame_equal(sequential_nulls, parallel_nulls)


def test_node_scan_null_only_reuses_clade_block_cache(tmp_path, monkeypatch):
    tree1 = tmp_path / "OG0001_tree.txt"
    tree2 = tmp_path / "OG0002_tree.txt"
    newick = "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    tree1.write_text(newick)
    tree2.write_text(newick)
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree1}\n{tree2}\n")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = np.array(
        ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"], dtype=object
    )
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    calls = 0
    original = node_scan_mod._derive_clade_blocks_uncached

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    node_scan_mod._CLADE_BLOCK_CACHE.clear()
    monkeypatch.setattr(node_scan_mod, "_derive_clade_blocks_uncached", counted)
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_prefilter_topk=1,
        node_null_perms=2,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=23,
    )

    out = run_node_scan_null_shard(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "null_cached",
        shard_index=0,
        n_shards=1,
        config=config,
        workers=1,
    )

    assert calls == 1
    assert len(pd.read_csv(out["nulls"])) == 4
    node_scan_mod._CLADE_BLOCK_CACHE.clear()


def test_node_scan_parallel_workers_match_sequential(tmp_path):
    tree1 = tmp_path / "OG0001_tree.txt"
    tree2 = tmp_path / "OG0002_tree.txt"
    newick = "((A_a_g1.t1,B_b_g1.t1,C_c_g1.t1),(D_d_g1.t1,E_e_g1.t1,F_f_g1.t1),(G_g_g1.t1,H_h_g1.t1));"
    tree1.write_text(newick)
    tree2.write_text(newick)
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree1}\n{tree2}\n")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("((A_a,B_b,C_c),(D_d,E_e,F_f),(G_g,H_h));")
    species = np.array(
        ["A_a", "B_b", "C_c", "D_d", "E_e", "F_f", "G_g", "H_h"], dtype=object
    )
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    config = NodeScanConfig(
        min_clade_size=2,
        min_out_size=2,
        min_total_positives=2,
        node_null_perms=2,
        node_prune_similarity=1.0,
        neff_threshold=999.0,
        run_stepwise=False,
        seed=22,
    )

    seq = run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "seq",
        config=config,
        workers=1,
        worker_threads=1,
    )
    par = run_node_scan(
        prep_npz=prep_npz,
        species_tree=species_tree,
        gene_tree_list=str(tree_list),
        out_prefix=tmp_path / "par",
        config=config,
        workers=2,
        worker_threads=1,
    )

    seq_df = (
        pd.read_csv(seq["summary"]).sort_values("orthogroup_id").reset_index(drop=True)
    )
    par_df = (
        pd.read_csv(par["summary"]).sort_values("orthogroup_id").reset_index(drop=True)
    )
    np.testing.assert_allclose(par_df["p_scan"], seq_df["p_scan"], rtol=0, atol=1e-12)
