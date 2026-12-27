"""What a server loads before it answers: a start is waited for, so it loads what it needs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import omnia_infer


def test_one_process_loads_no_channel_to_gateway_workers():
    """The messages of ``omnia.gateway.v1`` are thirty classes, 5 ms of a start of 330: only a
    server with gateway workers (``serve --workers N``) speaks them."""
    source = str(Path(omnia_infer.__file__).resolve().parents[1])
    code = ("import sys, omnia_infer.bootstrap.container; "
            "print([m for m in sys.modules if '.contracts.gateway.' in m])")

    said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True, env={**os.environ, "PYTHONPATH": source})

    assert said.stdout.strip() == "[]"
