"""``EngineUninstaller``: delete an engine's own env (Windows waits for files to unlock)."""

from __future__ import annotations

import shutil
import time
from pathlib import Path


class EngineUninstaller:
    #: How long a removal retries on Windows, where a just-stopped worker's DLLs can still be
    #: briefly locked by the OS after the process has exited.
    retry_seconds: float = 5.0

    def uninstall(self, engine_root: Path) -> None:
        deadline = time.monotonic() + self.retry_seconds
        while True:
            try:
                shutil.rmtree(engine_root, ignore_errors=False)
                return
            except FileNotFoundError:
                return
            except OSError:
                if time.monotonic() >= deadline:
                    shutil.rmtree(engine_root, ignore_errors=True)
                    return
                time.sleep(0.2)
