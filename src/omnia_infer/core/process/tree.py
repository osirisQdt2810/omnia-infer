"""A launched model's processes, as one thing to stop: :class:`ProcessTree`.

A model server is rarely one process. vLLM's EngineCore outlives its launcher holding the GPU,
and a worker forked after the leader bound its port holds that port. Stopping a model therefore
means ending its whole tree, and each operating system has its own way to hold a tree:

* POSIX: a process group of its own
  (:class:`~omnia_infer.core.process.posix_group.PosixProcessGroup`).
* Windows: a job object that kills its processes when it is closed
  (:class:`~omnia_infer.core.process.windows_job.WindowsJob`).

A model's replica (the serving layer's ``Worker``) only ever talks to this interface.

A tree whose owner died without stopping it (a node agent killed with its engines still running,
§5.5 phase 2) is ended from outside by the ids its owner last reported: :meth:`ProcessTree.
end_orphans`. On POSIX that is the group id; on Windows nothing is left to end, as a closed job
already ended its processes.
"""

from __future__ import annotations

import abc
import asyncio
import os
import subprocess
import time
from typing import IO, Iterable, Optional, Sequence, Union

#: Where a launched leader's output goes: a file, a ``subprocess`` constant, or the caller's.
Output = Union[IO[bytes], int, None]


class ProcessTree(abc.ABC):
    """One launched leader and every process it started."""

    def __init__(self, leader: subprocess.Popen) -> None:
        self.leader = leader
        #: The leader is reaped and what was left of the tree was killed when that was found.
        self.over = False

    @property
    def pid(self) -> int:
        """The leader's process id: on POSIX also the id of its group."""
        return self.leader.pid

    @classmethod
    def end_orphans(cls, pids: Iterable[int]) -> None:
        """End the trees led by ``pids`` whose owner is gone without stopping them. Nothing to
        do where the operating system ends them with their owner (a Windows job)."""
        return None

    @classmethod
    def for_platform(cls) -> type[ProcessTree]:
        """The tree that holds processes on this operating system."""
        if os.name == "nt":
            from omnia_infer.core.process.windows_job import WindowsJob

            return WindowsJob
        from omnia_infer.core.process.posix_group import PosixProcessGroup

        return PosixProcessGroup

    @classmethod
    @abc.abstractmethod
    def launch(cls, argv: Sequence[str], *, env: dict[str, str], stdout: Output,
               stderr: Output, pass_fds: Sequence[int] = ()) -> ProcessTree:
        """Start ``argv`` as the leader of a new tree. ``stdout``/``stderr``: a file, or a
        ``subprocess`` constant, or None to share the caller's; ``pass_fds``: POSIX, the
        descriptors it inherits (none else: PEP 446); ignored on Windows."""

    @abc.abstractmethod
    def poll(self) -> Optional[int]:
        """The leader's exit code, or None while it runs. Finding it exited ends the rest."""

    @abc.abstractmethod
    def terminate(self) -> None:
        """Ask the whole tree to stop, unless it is over."""

    @abc.abstractmethod
    def kill(self) -> None:
        """End the whole tree now: what cannot be refused."""

    @abc.abstractmethod
    async def gone(self, within: float) -> bool:
        """Whether every member has exited within ``within`` seconds, once the tree is over."""

    async def exited(self, within: float) -> bool:
        """Whether the tree is over, its leader reaped and the rest killed, within ``within``
        seconds."""
        deadline = time.monotonic() + within
        while self.poll() is None:
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.1)
        return True
