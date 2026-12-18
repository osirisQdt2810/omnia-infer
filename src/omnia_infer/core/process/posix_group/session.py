"""Linux and macOS: a model's processes are one process group, its own session."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import time
from typing import Iterable, Optional, Sequence

from omnia_infer.core.process.tree import Output, ProcessTree


class PosixProcessGroup(ProcessTree):
    """A launched model's processes: the leader, and every child it started.

    The group's id is the leader's pid (``start_new_session``), so the group can be signalled
    with the leader gone, and must be: vLLM's EngineCore outlives its launcher, holding the GPU.
    But a real signal, only while the leader is unreaped. Reaping frees that pid, and the kernel
    may give it to any new process group of this user, a shell job, say. So the leader is
    reaped here only, in :meth:`poll`, which SIGKILLs what is left of the group at that instant,
    the last one at which the id is surely the group's own, and the group gets no real signal
    again. From then on it is asked with signal 0 only, which sends nothing (see :meth:`gone`).
    """

    @classmethod
    def launch(cls, argv: Sequence[str], *, env: dict[str, str], stdout: Output,
               stderr: Output, pass_fds: Sequence[int] = ()) -> PosixProcessGroup:
        # Its own process group, so stopping it takes the worker children too. No stdin: the
        # gateway's may be the pipe its parent ends it with (serve --exit-with-stdin).
        return cls(subprocess.Popen(list(argv), env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                                    stderr=stderr, start_new_session=True,
                                    pass_fds=tuple(pass_fds)))

    @classmethod
    def end_orphans(cls, pids: Iterable[int]) -> None:
        """SIGKILL each group ``pids`` lead: the engines of a node agent that died without
        stopping them, by the leaders it last reported.

        Safe by the invariant :meth:`gone` relies on: while any member of a group lives, its
        id is given to no other group. A group already gone (or left with zombies only, which
        macOS answers with EPERM) is skipped in silence.
        """
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)

    def poll(self) -> Optional[int]:
        code = self.leader.poll()
        if code is not None and not self.over:
            self.over = True
            # macOS answers EPERM, not ESRCH, for a group left with zombies only.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.leader.pid, signal.SIGKILL)
        return code

    def signal(self, sig: int) -> None:
        """Send ``sig`` to the whole group, unless it is over.

        Safe while the leader is unreaped, even in the moment after it exits: its pid stays
        taken until it is reaped.
        """
        if self.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.leader.pid, sig)

    def terminate(self) -> None:
        self.signal(signal.SIGTERM)

    def kill(self) -> None:
        self.signal(signal.SIGKILL)

    async def gone(self, within: float) -> bool:
        """Whether every member has exited within ``within`` seconds, once the group is over.

        A killed worker still holds the port and the device's memory until it has finished
        dying, which can outlast its leader: a worker forked after the leader bound the port
        holds the listening socket. Asked with signal 0, which sends nothing, so safe with the
        leader reaped: while any member lives, the id cannot go to another group (Linux keeps
        the group's pid; XNU skips ids in use as a group or a session), and an id given away
        once they are gone can at worst keep this waiting until ``within`` is up.
        """
        deadline = time.monotonic() + within
        while True:
            try:
                os.killpg(self.leader.pid, 0)
            except (ProcessLookupError, PermissionError):  # EPERM: macOS, zombies only
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)
