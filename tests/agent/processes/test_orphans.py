"""``OrphanLedger``: recorded and forgotten group leaders persist in its file; a sweep ends only the
recorded groups one of whose processes carries this agent's mark (Linux, a fake ``/proc`` and
real sleepers), clears the file, and does nothing elsewhere."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from omnia_infer.agent.processes.orphans import OrphanLedger
from omnia_infer.core.process import PosixProcessGroup
from tests.helpers import group_alive


class Tree:
    ended: list[int] = []

    @classmethod
    def end_orphans(cls, pids):
        cls.ended = list(pids)


def _ledger(tmp_path, tree=Tree):
    return OrphanLedger(tmp_path / "runtime" / "agent-gpu-b.pids", "gpu-b", tree)


def test_record_and_forget_persist(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record(41)
    ledger.record(7)
    ledger.record(0)
    ledger.forget(41)
    ledger.forget(99)
    assert _ledger(tmp_path)._read() == {7}
    assert ledger.mark == ("OMNIA_INFER_AGENT_RUN", "gpu-b")


def _process(proc, pid, group, environ):
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    (folder / "stat").write_text(f"{pid} (python3 -m x) S 1 {group} {group} 0 0")
    (folder / "environ").write_bytes(b"\0".join(e.encode() for e in environ) + b"\0")


def test_a_sweep_ends_only_marked_groups(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    _process(proc, 100, 100, ["PATH=/bin"])
    _process(proc, 101, 100, ["PATH=/bin", "OMNIA_INFER_AGENT_RUN=gpu-b"])
    _process(proc, 200, 200, ["OMNIA_INFER_AGENT_RUN=gpu-c"])
    (proc / "self").mkdir()
    monkeypatch.setattr(OrphanLedger, "proc", proc)
    monkeypatch.setattr(sys, "platform", "linux")
    ledger = _ledger(tmp_path)
    for pid in (100, 200, 300):
        ledger.record(pid)
    assert ledger.sweep() == 1 and Tree.ended == [100]
    assert ledger._read() == set()


def test_elsewhere_a_sweep_only_clears(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    Tree.ended = []
    ledger = _ledger(tmp_path)
    ledger.record(100)
    assert ledger.sweep() == 0 and Tree.ended == [] and ledger._read() == set()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_real_leftovers_are_ended_only_when_marked(tmp_path):
    def sleeper(**env):
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                env={**os.environ, **env}, start_new_session=True)

    marked = sleeper(OMNIA_INFER_AGENT_RUN="gpu-b")
    stranger = sleeper()
    try:
        ledger = _ledger(tmp_path, PosixProcessGroup)
        ledger.record(marked.pid)
        ledger.record(stranger.pid)
        assert ledger.sweep() == 1
        marked.wait(timeout=5)
        time.sleep(0.1)
        assert not group_alive(marked.pid) and group_alive(stranger.pid)
    finally:
        for process in (marked, stranger):
            process.kill()
            process.wait()
