from collections.abc import Callable, Mapping
from pathlib import Path

import pytest


@pytest.fixture
def write_small_matrix() -> Callable[[Path], None]:
    def _write(path: Path) -> None:
        path.write_text(
            "\n".join(
                [
                    "feature_id\tA\tB",
                    "OG1\t1\t0",
                    "OG2\t0\t2",
                    "OG3\t3\t4",
                    "OG4\t5\t0",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    return _write


@pytest.fixture
def write_small_metadata() -> Callable[[Path, Mapping[str, str] | None], None]:
    def _write(path: Path, feature_types: Mapping[str, str] | None = None) -> None:
        types = {
            "OG1": "orthogroup",
            "OG2": "duplication_event",
            "OG4": "xenolog_orthogroup",
        }
        if feature_types:
            types.update(feature_types)
        path.write_text(
            "\n".join(
                [
                    "feature_id\tfeature_type\tparent_orthogroup_id",
                    f"OG1\t{types['OG1']}\tOG1",
                    f"OG2\t{types['OG2']}\tP2",
                    f"OG4\t{types['OG4']}\tP4",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    return _write
