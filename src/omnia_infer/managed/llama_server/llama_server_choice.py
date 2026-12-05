"""The llama-server chosen for one backend, or why there is none."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional

from omnia_infer.devices import Support
from omnia_infer.managed.llama_server.llama_server_check import LocalLlamaServer, shown
from omnia_infer.managed.pins import LlamaCppBuild


@dataclasses.dataclass(frozen=True)
class LlamaServerChoice:
    """The llama-server for one backend, or why there is none (``refusal``)."""

    backend: str
    #: ``local`` (the operator's own), ``pinned``, or "" for none.
    source: str = ""
    build: Optional[LlamaCppBuild] = None
    local: Optional[LocalLlamaServer] = None
    #: The configured path, for an operator's server that is not usable.
    path: Optional[Path] = None
    refusal: Optional[Support] = None

    @property
    def usable(self) -> bool:
        return self.refusal is None

    @property
    def fetches(self) -> bool:
        """Whether this is a prebuilt build to download (when it is not here yet)."""
        return self.usable and self.source == "pinned"

    def to_dict(self, installed: bool) -> dict[str, Any]:
        """``engines.llamacpp`` in the capability report, which every token holder reads: a
        path shows the user's home as ``~``, as every message here does."""
        out: dict[str, Any] = {"installed": installed and self.usable, "source": self.source}
        if self.local is not None:
            out.update(path=shown(self.local.path), backend=self.local.backend)
        elif self.path is not None:
            out["path"] = shown(self.path)
        if self.build is not None:
            out.update(backend=self.build.backend, tag=self.build.tag)
        if self.refusal is not None:
            out.update(reason_code=self.refusal.reason_code, reason=self.refusal.reason)
        return out
