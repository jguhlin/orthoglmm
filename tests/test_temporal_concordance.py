import tempfile
import importlib.util
from pathlib import Path

import numpy as np


_MOD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_candidates.py"
_SPEC = importlib.util.spec_from_file_location("verify_candidates", str(_MOD_PATH))
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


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
