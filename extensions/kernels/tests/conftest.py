"""``pytest extensions/kernels`` from a checkout: ``omnia_kernels`` imports from
``extensions/kernels/src``, with
nothing installed."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
