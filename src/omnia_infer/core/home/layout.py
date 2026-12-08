"""``HomeLayout``: the 0.6 home — ``config.toml``, ``engines/``, ``models/``, ``bin/``,
``runtime/``, ``state/`` (§2.9); the weights may live elsewhere (``models_root``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional


@dataclasses.dataclass(frozen=True)
class HomeLayout:
    root: Path
    #: Where downloaded weights live instead of ``<root>/models`` (``ModelsDirResolver``).
    models_root: Optional[Path] = None

    @property
    def config_file(self) -> Path:
        return self.root / "config.toml"

    @property
    def engines_dir(self) -> Path:
        return self.root / "engines"

    def engine_dir(self, engine: str) -> Path:
        return self.engines_dir / engine

    @property
    def model_cache(self) -> Path:
        return self.models_root or self.root / "models"

    def model_dir(self, kind: str, model_id: str) -> Path:
        return self.model_cache / kind / model_id

    @property
    def bin_dir(self) -> Path:
        return self.root / "bin"

    @property
    def cuda_dir(self) -> Path:
        return self.bin_dir / "cuda"

    @property
    def runtime_dir(self) -> Path:
        return self.root / "runtime"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def tokens_file(self) -> Path:
        return self.state_dir / "tokens.json"

    @property
    def settings_file(self) -> Path:
        return self.state_dir / "settings.json"

    @property
    def install_record_file(self) -> Path:
        return self.state_dir / "installed.json"

    @property
    def library_file(self) -> Path:
        return self.state_dir / "library.json"

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def gateway_lock_file(self) -> Path:
        return self.state_dir / "gateway.lock"

    def ensure(self) -> None:
        for folder in (self.engines_dir, self.model_cache, self.bin_dir, self.runtime_dir,
                      self.state_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)
