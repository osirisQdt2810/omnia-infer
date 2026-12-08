"""Where downloaded model WEIGHTS live: the home's ``models/`` unless told otherwise.

Engine envs and state stay under the home whatever this says; only the weights (every fetch,
every engine's own cache — ``HF_HUB_CACHE``, ``LLAMA_CACHE`` — through ``HomeLayout.model_cache``)
follow it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from omnia_infer.core.home.tables import TomlTable

#: The environment variable that names the weights folder when ``--models-dir`` does not.
MODELS_DIR_ENV = "OMNIA_INFER_MODELS_DIR"


@dataclasses.dataclass(frozen=True)
class ModelsDirResolver:
    """Decides the weights folder for one home."""

    home_root: Path

    def resolve(self, explicit: str | Path | None = None) -> Path:
        """``explicit`` (``--models-dir``) first, then ``OMNIA_INFER_MODELS_DIR``, then
        ``[paths] models`` in the home's ``config.toml`` (relative to the home), then
        ``<home>/models``."""
        chosen = explicit or os.environ.get(MODELS_DIR_ENV)
        if chosen:
            return Path(chosen).expanduser().resolve()
        configured = TomlTable(self.home_root / "config.toml", "paths").read().get("models")
        if configured:
            return (self.home_root / Path(configured).expanduser()).resolve()
        return (self.home_root / "models").resolve()
