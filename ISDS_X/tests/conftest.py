"""Ensure candidate-package tests resolve `ISDS` to ISDS_X/ISDS, not the original.

Run candidate tests with:   pytest ISDS_X/tests
Run original infra tests with:  pytest tests/
"""
from __future__ import annotations

# Candidate tests import isdsx.core explicitly and do not shadow ISDS.