"""``ModelLibrary``: ``state/library.json`` — per model: weights present, where, disk use.

A model's ENVIRONMENT is not recorded here: it is its resolved engine's own install for a mode
(``InstallRecord``), shared by every model on that engine (``EngineService.env_state``).

Holds: ``LibraryEntry``, ``ModelLibrary``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Optional


@dataclasses.dataclass(frozen=True)
class LibraryEntry:
    weights_present: bool = False
    weights_mib: int = 0
    #: The folder they were fetched into: the weights folder is configurable (``--models-dir``),
    #: so weights fetched under another one are not there for this run.
    weights_dir: str = ""

    def present_in(self, folder: Path) -> bool:
        """Whether the weights are present in ``folder`` (``HomeLayout.model_dir``)."""
        return self.weights_present and self.weights_dir == str(folder)


class ModelLibrary:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> dict[str, LibraryEntry]:
        """Every entry; a field this version no longer keeps (0.7.4's ``prepared_modes``,
        ``engines``) is ignored, and dropped at the next write."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        return {model_id: LibraryEntry(entry.get("weights_present", False),
                                      entry.get("weights_mib", 0),
                                      entry.get("weights_dir", ""))
               for model_id, entry in data.items()}

    def entry(self, model_id: str) -> LibraryEntry:
        return self.read().get(model_id, LibraryEntry())

    def tracks(self, model_id: str) -> bool:
        """Whether this model has an entry at all — a hand-config ``[[models]]`` model is
        served without ever being fetched through here, so it never gets one
        (``InferenceService``'s own "is this ready" check only applies to a model this
        tracks)."""
        return model_id in self.read()

    def mark_weights(self, model_id: str, *, present: bool, weights_mib: int = 0,
                    weights_dir: Optional[Path] = None) -> None:
        records = self.read()
        existing = records.get(model_id, LibraryEntry())
        records[model_id] = dataclasses.replace(
            existing, weights_present=present, weights_mib=weights_mib,
            weights_dir=str(weights_dir) if weights_dir is not None else "")
        self._write(records)

    def remove_weights(self, model_id: str) -> None:
        """Mark a tracked model's weights gone. Its entry stays, so a model still selected is
        reported not ready (missing weights) instead of being forwarded to a worker with
        nothing to load; an untracked model gets no entry."""
        if self.tracks(model_id):
            self.mark_weights(model_id, present=False)

    def _write(self, records: dict[str, LibraryEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = {model_id: {"weights_present": entry.weights_present,
                          "weights_mib": entry.weights_mib, "weights_dir": entry.weights_dir}
               for model_id, entry in records.items()}
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
