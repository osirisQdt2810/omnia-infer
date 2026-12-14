#!/usr/bin/env python3
"""Record the gateway worker's HTTP transcript vectors (1.1, D44) through omnia-infer's own
Python worker: ``contracts/conformance/gateway/v1/http/<session>.jsonl``, one per session of
``tests/fakes/gateway_http.py``'s ``SCRIPT``.

    python -m scripts.contracts.record_gateway_http

Run it when a session's requests change, or when the Python worker's answers change on purpose
(then review the vectors' diff: every other worker must answer the same). It ignores
``OMNIA_INFER_GATEWAY_COMMAND``: the vectors are always the Python worker's.
``tests/contracts/test_gateway_http_swap.py`` replays them against any worker.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tests.fakes.gateway_http import record  # noqa: E402


def main() -> int:
    os.environ.pop("OMNIA_INFER_GATEWAY_COMMAND", None)
    with tempfile.TemporaryDirectory(prefix="record-http-") as scratch:
        for path in asyncio.run(record(Path(scratch))):
            print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
