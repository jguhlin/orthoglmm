from pathlib import Path

import jax.numpy as jnp
import numpy as np

from orthoglmm.permutation import (
    _append_uncovered_singletons,
    _leaf_label,
    _normalize_species_label,
    derive_clade_blocks,
    permute_within_blocks,
)
from orthoglmm.species_labels import leaf_label


class _LeafWithTaxon:
    class Taxon:
        label = "Taxon_label"

    taxon = Taxon()
    label = "ignored"


class _LeafWithoutTaxon:
    taxon = None
    label = "Node_label"


def test_normalize_species_label_handles_orthofinder_gene_labels():
    assert (
        _normalize_species_label("Genus_species_gene42|transcript") == "Genus_species"
    )
    assert _normalize_species_label("Genus|transcript") == "Genus"
    assert _normalize_species_label("  Genus_species  ") == "Genus_species"
    assert _normalize_species_label("") == ""


def test_leaf_label_prefers_taxon_label_and_falls_back_to_node_label():
    assert _leaf_label is leaf_label
    assert _leaf_label(_LeafWithTaxon()) == "Taxon_label"
    assert _leaf_label(_LeafWithoutTaxon()) == "Node_label"


def test_append_uncovered_singletons_preserves_existing_blocks():
    blocks = [[2, 0]]

    out = _append_uncovered_singletons(blocks, 4)

    assert out == [[2, 0], [1], [3]]
    assert out is blocks


def test_derive_clade_blocks_target_one_does_not_read_tree(tmp_path: Path):
    missing_tree = tmp_path / "missing.nwk"

    assert derive_clade_blocks(str(missing_tree), ["A_a", "B_b"], target_blocks=1) == [
        [0, 1]
    ]


def test_derive_clade_blocks_maps_labels_and_adds_missing_species(tmp_path: Path):
    tree = tmp_path / "species.nwk"
    tree.write_text(
        "((Genus_species_gene1|tx,Other_species_gene2|tx),(Third_species,Fourth_species));\n",
        encoding="utf-8",
    )
    species = ["Genus_species", "Other_species", "Third_species", "Missing_species"]

    blocks = derive_clade_blocks(str(tree), species, target_blocks=4)

    flattened = sorted(idx for block in blocks for idx in block)
    assert flattened == [0, 1, 2, 3]
    assert [3] in blocks


def test_derive_clade_blocks_unsplittable_tree_still_covers_species(tmp_path: Path):
    tree = tmp_path / "single.nwk"
    tree.write_text("(Only_species);\n", encoding="utf-8")

    blocks = derive_clade_blocks(
        str(tree), ["Only_species", "Absent_species"], target_blocks=8
    )

    assert blocks == [[0], [1]]


def test_permute_within_blocks_accepts_jax_arrays_and_preserves_input():
    y = jnp.asarray([0.0, 1.0, 2.0, 3.0])

    out = permute_within_blocks(y, [[0, 1, 2], [3]], np.random.default_rng(2))

    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(np.asarray(y), np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(np.sort(out[:3]), np.array([0.0, 1.0, 2.0]))
    assert out[3] == 3.0


def test_permute_within_blocks_empty_blocks_returns_copy():
    y = np.array([1.0, 2.0, 3.0])

    out = permute_within_blocks(y, [], np.random.default_rng(1))

    assert out is not y
    np.testing.assert_array_equal(out, y)
