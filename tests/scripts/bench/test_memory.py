"""``scripts/bench/memory.py``: a process tree's sampled peak, and one process's exact lifetime
peak footprint on macOS."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from omnia_infer.engines.registry import ENGINES
from scripts.bench.memory import MemorySampler, PeakFootprint


@pytest.mark.skipif(sys.platform == "win32", reason="ps: the script is the Mac's")
def test_the_sampler_finds_a_process_s_children():
    parent = subprocess.Popen([sys.executable, "-c",
                               "import subprocess, sys, time; "
                               "c = subprocess.Popen([sys.executable, '-c', "
                               "'import time; time.sleep(30)']); time.sleep(30)"])
    try:
        for _ in range(100):
            children = MemorySampler.descendants(parent.pid)
            if children:
                break
            time.sleep(0.05)
        assert len(children) == 1
        assert MemorySampler(parent.pid).sample() > 0
    finally:
        for pid in MemorySampler.descendants(parent.pid):
            subprocess.run(["kill", str(pid)], check=False)
        parent.kill()
        parent.wait()


@pytest.mark.skipif(sys.platform != "darwin", reason="the kernel keeps it on macOS only")
def test_the_lifetime_peak_counts_memory_already_given_back():
    child = subprocess.Popen([sys.executable, "-c",
                              "b = bytearray(200 * 1024 * 1024)\n"
                              "for i in range(0, len(b), 4096): b[i] = 1\n"
                              "del b\nimport time; time.sleep(30)"])
    try:
        peak = 0.0
        for _ in range(100):
            peak = PeakFootprint.mib(child.pid) or 0.0
            if peak > 190:
                break
            time.sleep(0.05)
        assert peak > 190
    finally:
        child.kill()
        child.wait()


def test_a_gone_process_has_no_peak():
    assert PeakFootprint.mib(2 ** 22 + 12345) is None


def test_the_worker_is_found_by_its_command_line(monkeypatch):
    speech = f"omnia_infer.engines.worker {ENGINES.get('sherpa_onnx').worker_path()}"
    voice = f"omnia_infer.engines.worker {ENGINES.get('piper').worker_path()}"
    listing = (f"  7 /x/python -m {voice} --model-id moonshine-base --port 4100\n"
               f"  {os.getpid()} /x/python -m {speech} --model-id moonshine-base --model-dir /m "
               "--host 127.0.0.1 --port 4100\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("R", (), {"stdout": listing}))
    assert PeakFootprint.worker_pid("moonshine-base") == os.getpid()
    assert PeakFootprint.worker_pid("moonshine-base", port=4100) == os.getpid()
    assert PeakFootprint.worker_pid("moonshine-base", port=4101) is None
    assert PeakFootprint.worker_pid("moonshine-tiny") is None
