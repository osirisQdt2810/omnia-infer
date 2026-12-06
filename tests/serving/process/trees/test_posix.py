"""POSIX: a model's processes are one process group, signalled only while it is surely ours."""

from __future__ import annotations

import os
import types

import pytest

from omnia_infer.serving.process.trees import PosixProcessGroup
from tests.helpers import posix_only


@posix_only
class TestTheGroupOnceItIsOver:
    """After the leader is reaped a real signal may reach a stranger, so the group is only ever
    asked with signal 0 again. No process is signalled here: os.killpg is a stand-in."""

    @pytest.fixture
    def killpg(self, monkeypatch):
        sent, answers = [], []

        def fake(pgid, sig):
            sent.append(sig)
            answer = answers.pop(0) if answers else None
            if answer is not None:
                raise answer

        monkeypatch.setattr(os, "killpg", fake)
        return sent, answers

    @pytest.mark.parametrize("end", [ProcessLookupError, PermissionError])
    async def test_its_members_are_waited_for_with_signal_zero_only(self, killpg, end):
        """PermissionError: macOS, for a group of zombies only."""
        sent, answers = killpg
        answers.extend([None, None, end()])
        group = PosixProcessGroup(types.SimpleNamespace(pid=4242))
        assert await group.gone(within=5.0)
        assert sent == [0, 0, 0]

    async def test_the_wait_gives_up_at_its_deadline(self, killpg):
        """A member alive past it, or an id given to another group, only ends the wait."""
        sent, _ = killpg
        group = PosixProcessGroup(types.SimpleNamespace(pid=4242))
        assert not await group.gone(within=0.2)
        assert set(sent) == {0}


@posix_only
class TestStopping:
    def test_a_stop_asks_the_whole_group_and_a_kill_ends_it(self, monkeypatch):
        import signal

        sent = []
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
        group = PosixProcessGroup(types.SimpleNamespace(pid=4242, poll=lambda: None))
        group.terminate()
        group.kill()
        assert sent == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)]


@posix_only
def test_a_model_never_shares_the_gateways_stdin(monkeypatch):
    """The gateway's stdin may be the pipe its parent ends it with (serve --exit-with-stdin)."""
    import subprocess

    seen = {}
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: seen.update(kwargs))
    PosixProcessGroup.launch(["llama-server"], env={}, stdout=None, stderr=None)
    assert seen["stdin"] is subprocess.DEVNULL and seen["start_new_session"]
