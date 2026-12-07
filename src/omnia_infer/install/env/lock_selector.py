"""``LockSelector``: ``(engine, os, arch, accelerator) -> its lock file``.

Locks live as package data under ``inference/engines/locks/<engine>/<os>-<arch>-<accel>.txt``, generated
by ``scripts/lock_engines.py`` and checked in. A missing lock means the mode is unsupported
(``no_lock_for_platform``), never an unhashed install.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import omnia_infer.inference.engines

#: ``locks/`` inside the engines package (package data).
_DEFAULT_ROOT = Path(omnia_infer.inference.engines.__file__).resolve().parent / "locks"


class LockSelector:
    def __init__(self, locks_root: Optional[Path] = None) -> None:
        self._root = locks_root or _DEFAULT_ROOT

    def path_for(self, engine: str, os_name: str, arch: str, accelerator: str) -> Path:
        return self._root / engine / f"{os_name}-{arch}-{accelerator}.txt"

    def exists(self, engine: str, os_name: str, arch: str, accelerator: str) -> bool:
        return self.path_for(engine, os_name, arch, accelerator).is_file()
