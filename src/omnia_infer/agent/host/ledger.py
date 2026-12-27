"""``OrphanLedger``: the engines a node agent started, written down so that the next start of the
agent can end those it left behind when it died. On another machine nobody else does: this
host's coordinator ends an agent's leftovers by the pids it last reported, a node's own agent has
to do it itself.

Each engine's process group leader is recorded once spawned and forgotten once stopped. At start
:meth:`OrphanLedger.sweep` ends the groups still recorded, on Linux only and only a group one of
whose processes carries ``OMNIA_INFER_AGENT_RUN=<agent id>`` in its environment (every engine the
agent starts carries it), so a reused pid is never someone else's group. On Windows the agent's
job object already ended its engines' nested jobs; on macOS a process's environment cannot be
read, and nothing is swept (a documented gap).
"""

from __future__ import annotations

import contextlib
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Iterator

if TYPE_CHECKING:
    from omnia_infer.core.process.tree import ProcessTree

_LOG = logging.getLogger(__name__)


class OrphanLedger:
    """One agent's record of its engines' group leaders, one pid per line in ``path``."""

    #: Carried in every engine's environment: whose engine it is.
    MARK_ENV: ClassVar[str] = "OMNIA_INFER_AGENT_RUN"
    #: Where processes are read from (Linux).
    proc: ClassVar[Path] = Path("/proc")

    def __init__(self, path: Path, agent_id: str, tree: type["ProcessTree"]) -> None:
        """``tree``: this platform's ``ProcessTree``, whose ``end_orphans`` ends a group."""
        self.path = path
        self.agent_id = agent_id
        self._tree = tree

    @property
    def mark(self) -> tuple[str, str]:
        """The environment entry every engine of this agent carries."""
        return self.MARK_ENV, self.agent_id

    def record(self, pid: int) -> None:
        if pid:
            self._write(self._read() | {pid})

    def forget(self, pid: int) -> None:
        pids = self._read()
        if pid in pids:
            self._write(pids - {pid})

    def sweep(self) -> int:
        """End every recorded group that is still this agent's (Linux); clear the record. The
        number of groups ended."""
        ended = [pid for pid in sorted(self._read()) if self._marked(pid)] \
            if sys.platform.startswith("linux") else []
        if ended:
            _LOG.warning("ending %d engine(s) a previous run of agent %s left: %s", len(ended),
                         self.agent_id, ", ".join(map(str, ended)))
            self._tree.end_orphans(ended)
        self._write(set())
        return len(ended)

    def _marked(self, group: int) -> bool:
        """Whether a live process of ``group`` carries this agent's mark."""
        wanted = f"{self.MARK_ENV}={self.agent_id}".encode()
        return any(wanted in self._environ(pid).split(b"\0") for pid in self._members(group))

    def _members(self, group: int) -> Iterator[int]:
        for entry in self.proc.iterdir():
            if not entry.name.isdigit():
                continue
            with contextlib.suppress(OSError, ValueError, IndexError):
                # ``stat``: "pid (comm) state ppid pgrp ...", comm may hold spaces.
                fields = (entry / "stat").read_text().rpartition(")")[2].split()
                if int(fields[2]) == group:
                    yield int(entry.name)

    def _environ(self, pid: int) -> bytes:
        try:
            return (self.proc / str(pid) / "environ").read_bytes()
        except OSError:
            return b""

    def _read(self) -> set[int]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return set()
        return {int(line) for line in text.split() if line.isdigit()}

    def _write(self, pids: set[int]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(f"{pid}\n" for pid in sorted(pids)), encoding="utf-8")
        tmp.replace(self.path)
