"""``ModelLibrary``: ``state/library.json`` — per model × mode: prepared, weights present, disk
use. The reference count :class:`~omnia_infer.inference.install.engine.EngineUninstaller`'s
``prune()`` (via services) reads to decide an engine env is no longer needed by anything.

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
    #: Modes this model's environment is prepared in.
    prepared_modes: tuple[str, ...] = ()
    weights_present: bool = False
    weights_mib: int = 0
    #: The engine resolved for each prepared mode (so prune() can count references).
    engines: tuple[str, ...] = ()


class ModelLibrary:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> dict[str, LibraryEntry]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        return {model_id: LibraryEntry(tuple(entry.get("prepared_modes", ())),
                                      entry.get("weights_present", False),
                                      entry.get("weights_mib", 0),
                                      tuple(entry.get("engines", ())))
               for model_id, entry in data.items()}

    def entry(self, model_id: str) -> LibraryEntry:
        return self.read().get(model_id, LibraryEntry())

    def tracks(self, model_id: str) -> bool:
        """Whether this model has an entry at all — a hand-config ``[[models]]`` model is
        served without ever being prepared/fetched through here, so it never gets one
        (``InferenceService``'s own "is this ready" check only applies to a model this
        tracks)."""
        return model_id in self.read()

    def mark_prepared(self, model_id: str, mode: str, engine: str) -> None:
        records = self.read()
        existing = records.get(model_id, LibraryEntry())
        records[model_id] = dataclasses.replace(
            existing, prepared_modes=tuple(sorted({*existing.prepared_modes, mode})),
            engines=tuple(sorted({*existing.engines, engine})))
        self._write(records)

    def mark_weights(self, model_id: str, *, present: bool, weights_mib: int = 0) -> None:
        records = self.read()
        existing = records.get(model_id, LibraryEntry())
        records[model_id] = dataclasses.replace(existing, weights_present=present,
                                                weights_mib=weights_mib)
        self._write(records)

    def remove(self, model_id: str, *, mode: Optional[str] = None,
              part: str = "all") -> None:
        """``part``: ``"weights"``, ``"env"`` (one ``mode``, or every mode with None) or
        ``"all"``."""
        records = self.read()
        existing = records.get(model_id)
        if existing is None:
            return
        weights_present = existing.weights_present
        prepared = existing.prepared_modes
        if part in ("weights", "all"):
            weights_present = False
        if part in ("env", "all"):
            prepared = () if mode is None else tuple(m for m in prepared if m != mode)
        if not prepared and not weights_present:
            del records[model_id]
        else:
            records[model_id] = dataclasses.replace(existing, prepared_modes=prepared,
                                                    weights_present=weights_present)
        self._write(records)

    def engines_in_use(self) -> set[str]:
        """Every engine at least one model's prepared mode still references."""
        return {engine for entry in self.read().values() if entry.prepared_modes
               for engine in entry.engines}

    def _write(self, records: dict[str, LibraryEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = {model_id: {"prepared_modes": list(entry.prepared_modes),
                          "weights_present": entry.weights_present,
                          "weights_mib": entry.weights_mib, "engines": list(entry.engines)}
               for model_id, entry in records.items()}
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
