"""A launched model's processes, as one thing to stop: :class:`ProcessTree`.

A model server is rarely one process. vLLM's EngineCore outlives its launcher holding the GPU,
and a worker forked after the leader bound its port holds that port. Stopping a model therefore
means ending its whole tree, and each operating system has its own way to hold a tree:

* POSIX: a process group of its own
  (:class:`~omnia_infer.engines.process.trees.posix.PosixProcessGroup`).
* Windows: a job object that kills its processes when it is closed
  (:class:`~omnia_infer.engines.process.trees.windows.WindowsJob`).

:class:`~omnia_infer.engines.process.ProcessEngine` only ever talks to this interface.
"""

from __future__ import annotations

import abc
import asyncio
import os
import subprocess
import time
from typing import IO, Optional, Sequence


class ProcessTree(abc.ABC):
    """One launched leader and every process it started."""

    def __init__(self, leader: subprocess.Popen) -> None:
        self.leader = leader
        #: The leader is reaped and what was left of the tree was killed when that was found.
        self.over = False

    @classmethod
    def for_platform(cls) -> type[ProcessTree]:
        """The tree that holds processes on this operating system."""
        if os.name == "nt":
            from omnia_infer.engines.process.trees.windows import WindowsJob

            return WindowsJob
        from omnia_infer.engines.process.trees.posix import PosixProcessGroup

        return PosixProcessGroup

    @classmethod
    @abc.abstractmethod
    def launch(cls, argv: Sequence[str], *, env: dict[str, str], stdout: IO[bytes],
               stderr: IO[bytes]) -> ProcessTree:
        """Start ``argv`` as the leader of a new tree."""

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
