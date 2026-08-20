"""Ensure candidate-package tests resolve `ISDS` to ISDS_X/ISDS, not the original.

Run candidate tests with:   pytest ISDS_X/tests
Run original infra tests with:  pytest tests/
"""
from __future__ import annotations

import pathlib
import sys

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Remove any already-imported original ISDS modules so the candidate package wins.
for _name in list(sys.modules):
    if _name == "ISDS" or _name.startswith("ISDS."):
        del sys.modules[_name]

if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))