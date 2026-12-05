"""The display adapters Windows lists, with or without their driver: how a GPU whose driver is
missing is still found, and named in the reason it cannot be used."""

from __future__ import annotations

import os
import subprocess
from typing import ClassVar, Optional


class DisplayAdapters:
    """Windows' display adapters by name. Asked once per process: it runs PowerShell, and the
    adapters do not change under a running gateway. None anywhere but Windows."""

    _names: ClassVar[Optional[tuple[str, ...]]] = None

    @classmethod
    def names(cls) -> tuple[str, ...]:
        if cls._names is None:
            cls._names = cls._ask() if os.name == "nt" else ()
        return cls._names

    @classmethod
    def any(cls, *words: str) -> bool:
        """Whether an adapter's name holds one of ``words`` (case aside)."""
        return any(word in name.lower() for name in cls.names() for word in words)

    @staticmethod
    def _ask() -> tuple[str, ...]:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=30,
                # A gateway started without a console (by Omnia) would flash one open.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        except (OSError, subprocess.SubprocessError):
            return ()
        return tuple(line.strip() for line in out.splitlines() if line.strip())
