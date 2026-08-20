from __future__ import annotations

import sys
from pathlib import Path

# Ensure the candidate package is importable in tests that opt in.
PKG = Path(__file__).resolve().parents[2]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))