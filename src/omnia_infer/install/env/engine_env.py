"""``EngineEnv``: one engine's own venv — its interpreter, scripts and site-packages (§2.6
"Environments belong to omnia-infer", D3)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class EngineEnv:
    #: ``<home>/engines/<engine>/env/``.
    root: Path
    #: ``<home>/models/`` — weights live here, shared across every engine env.
    model_cache: Path
    #: Extra folders a launched worker loads libraries from (a GPU runtime's, §2.4).
    library_dirs: tuple[str, ...] = ()

    @property
    def python(self) -> Path:
        return self.bin_path("python")

    def bin_path(self, name: str) -> Path:
        folder = "Scripts" if os.name == "nt" else "bin"
        suffix = ".exe" if os.name == "nt" else ""
        return self.root / folder / f"{name}{suffix}"

    @property
    def site_dir(self) -> Path:
        if os.name == "nt":
            return self.root / "Lib" / "site-packages"
        matches = sorted((self.root / "lib").glob("python3.*/site-packages"))
        return matches[0] if matches else self.root / "lib" / "site-packages"

    @property
    def installed(self) -> bool:
        return self.python.is_file()
