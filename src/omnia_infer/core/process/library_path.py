"""Where this operating system looks for a program's shared libraries."""

from __future__ import annotations

import os
import sys
from typing import Iterable


class LibraryPath:
    """The search-path variable for shared libraries, and putting folders first in it."""

    @staticmethod
    def variable() -> str:
        """``PATH`` on Windows (DLLs), ``DYLD_LIBRARY_PATH`` on macOS, ``LD_LIBRARY_PATH``
        elsewhere."""
        return ("PATH" if sys.platform == "win32" else
                "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")

    @classmethod
    def prepend(cls, env: dict[str, str], folders: Iterable[str]) -> dict[str, str]:
        """``env`` with ``folders`` first where this OS looks for shared libraries."""
        folders = [str(f) for f in folders if f]
        if not folders:
            return env
        name = cls.variable()
        existing = env.get(name, "")
        env[name] = os.pathsep.join([*folders, *([existing] if existing else [])])
        return env
