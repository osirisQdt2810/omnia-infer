"""What holds for the suite as a whole: it leaves no engine running."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess

import pytest


@pytest.fixture(scope="session", autouse=True)
def no_fake_engine_outlives_the_run():
    """An engine whose agent a test killed has nobody left to end it (on Windows, its job does):
    each says on its command line which run it belongs to."""
    yield
    if os.name != "posix" or shutil.which("ps") is None:
        return
    listed = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True,
                            check=True).stdout.splitlines()
    left = [line.strip() for line in listed if f"engine_server --owner {os.getpid()} " in line]
    for line in left:
        os.kill(int(line.split()[0]), signal.SIGKILL)
    assert left == [], "a test left these engines running"
