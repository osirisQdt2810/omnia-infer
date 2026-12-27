"""``InstallRecord``: ``engines/<name>/installed.json`` — each engine mode installed, its
lock's SHA-256, the omnia-infer version and the time.

Holds: ``EngineInstallEntry``, ``InstallRecord``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Optional


@dataclasses.dataclass(frozen=True)
class EngineInstallEntry:
    modes: tuple[str, ...]
    lock_sha256: str
    server_version: str
    installed_at: str
    #: ``"default"`` (the dedicated ``<home>/engines/<name>/env/``) or ``"operator"`` (an
    #: operator's own binary, adopted: nothing was installed).
    env: str = "default"
    #: Why it is not installed though a model wants it: it cannot run here
    #: (``Engine.must_import``). "" for one that is.
    unable: str = ""


class InstallRecord:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> dict[str, EngineInstallEntry]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        return {name: EngineInstallEntry(tuple(entry["modes"]), entry["lock_sha256"],
                                        entry["server_version"], entry["installed_at"],
                                        entry.get("env", "default"), entry.get("unable", ""))
               for name, entry in data.items()}

    def is_installed(self, engine: str, mode: str, lock_sha256: str) -> bool:
        """Whether ``engine``'s ``mode`` is recorded with exactly this lock hash (a different
        hash means ``update_available``, not installed)."""
        entry = self.read().get(engine)
        return entry is not None and mode in entry.modes and entry.lock_sha256 == lock_sha256

    def take_over(self, engine: str, parent: str, lock_sha256: str) -> None:
        """``engine`` was a part of ``parent`` and has its environment now, all that this lock
        names in it; ``parent`` is not installed any more."""
        records = self.read()
        records[engine] = dataclasses.replace(records.pop(parent), lock_sha256=lock_sha256)
        self._write(records)

    def mark_unable(self, engine: str, why: str) -> None:
        """``engine`` cannot run here, and so is not installed."""
        records = self.read()
        records[engine] = EngineInstallEntry((), "", "", time.strftime("%Y-%m-%dT%H:%M:%S"),
                                             unable=why)
        self._write(records)

    def unable(self, engine: str) -> str:
        """Why ``engine`` cannot run here; "" where nothing says so."""
        entry = self.read().get(engine)
        return entry.unable if entry is not None else ""

    def may_try_again(self, engine: str) -> None:
        """Forget that ``engine`` could not run here."""
        if self.unable(engine):
            self.remove(engine)

    def mark_installed(self, engine: str, mode: str, lock_sha256: str,
                      server_version: str) -> None:
        records = self.read()
        existing = records.get(engine)
        modes = tuple(sorted({*(existing.modes if existing else ()), mode}))
        records[engine] = EngineInstallEntry(modes, lock_sha256, server_version,
                                             time.strftime("%Y-%m-%dT%H:%M:%S"))
        self._write(records)

    def adopt(self, engine: str, modes: tuple[str, ...], server_version: str, *,
             env: str = "operator") -> None:
        """Record ``engine`` as already installed for ``modes``, ADDED to any it already has
        (an operator binary: nothing was installed, so there is no lock to check it against —
        only :attr:`env` matters)."""
        records = self.read()
        existing = records.get(engine)
        modes = tuple(sorted({*(existing.modes if existing else ()), *modes}))
        records[engine] = EngineInstallEntry(modes, "", server_version,
                                             time.strftime("%Y-%m-%dT%H:%M:%S"), env)
        self._write(records)

    def remove(self, engine: str, mode: Optional[str] = None) -> None:
        records = self.read()
        existing = records.get(engine)
        if existing is None:
            return
        if mode is None:
            del records[engine]
        else:
            remaining = tuple(m for m in existing.modes if m != mode)
            if remaining:
                records[engine] = dataclasses.replace(existing, modes=remaining)
            else:
                del records[engine]
        self._write(records)

    def _write(self, records: dict[str, EngineInstallEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = {name: {"modes": list(entry.modes), "lock_sha256": entry.lock_sha256,
                      "server_version": entry.server_version, "installed_at": entry.installed_at,
                      "env": entry.env, **({"unable": entry.unable} if entry.unable else {})}
               for name, entry in records.items()}
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
