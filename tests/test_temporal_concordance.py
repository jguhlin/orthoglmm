import tempfile
from importlib.machinery import SourceFileLoader

import numpy as np


mod = SourceFileLoader("verify_candidates", "scripts/verify_candidates.py").load_module()


def _write_tree(newick: str) -> str:
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".nwk")
    tf.write(newick.encode())
    tf.flush()
    return tf.name


def test_temporal_concordance_synchronous():
    tree = "((A:1,B:1):1);"
    path = _write_tree(tree)
    trait = {"A": 0, "B": 1}
    gene = {"A": 0, "B": 1}
    score, cls = mod.evaluate_temporal_concordance(path, trait, gene, ["B"])
    assert np.isclose(score, 1.0)
    assert cls == "Synchronous"
