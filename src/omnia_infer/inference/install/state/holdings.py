"""``Holdings``: what this machine holds installed, as a node agent reports it to the coordinator
(``Snapshot.installed``): every engine env prepared here (not an operator's own binary, whose
path is this machine's alone), with its modes, and every model whose weights are present in this
machine's weights folder. The coordinator places a model on a node only if the node holds both.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from omnia_infer.inference.agents.protocol import Installed, InstalledEngine

if TYPE_CHECKING:
    from omnia_infer.inference.install.state.engines import InstallRecord
    from omnia_infer.inference.install.state.models import ModelLibrary


class Holdings:
    """Reads the install record and the model library (blocking file reads: call it off the
    event loop)."""

    def __init__(self, record: "InstallRecord", library: "ModelLibrary", models: Path) -> None:
        """``models``: this machine's weights folder (``HomeLayout.model_cache``); weights
        recorded elsewhere are not where a launch here looks for them."""
        self._record = record
        self._library = library
        self._models = models

    def read(self) -> Installed:
        engines = tuple(InstalledEngine(name, tuple(entry.modes))
                        for name, entry in sorted(self._record.read().items())
                        if entry.env == "default" and entry.modes)
        models = tuple(sorted(
            model_id for model_id, entry in self._library.read().items()
            if entry.weights_present and entry.weights_dir
            and self._here(model_id, Path(entry.weights_dir))))
        return Installed(engines, models)

    def _here(self, model_id: str, recorded: Path) -> bool:
        """Whether the weights are in the folder a launch here reads them from,
        ``<models>/<kind>/<id>`` (the recorded one's kind): fetched there, or moved there
        intact since (``--models-dir`` changed: files, none a fetch left unfinished); a folder
        elsewhere never counts."""
        folder = self._models / recorded.parent.name / model_id
        files = [f for f in folder.rglob("*") if f.is_file()] if folder.is_dir() else []
        if folder == recorded:
            return bool(files)
        # Moved there: the weights, and nothing a fetch left unfinished (``.part``).
        return bool(files) and not any(f.name.endswith(".part") for f in files)
