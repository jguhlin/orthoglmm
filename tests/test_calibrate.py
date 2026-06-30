from __future__ import annotations

import scripts.calibrate as calibrate
from orthoglmm.calibrate_cli import build_parser


def test_calibrate_entrypoint_uses_package_parser():
    assert calibrate.build_parser is build_parser
    assert callable(calibrate.main)
