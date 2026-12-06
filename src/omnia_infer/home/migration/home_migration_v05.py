"""``HomeMigrationV05``: an existing 0.3/0.4/0.5 home onto the 0.6 layout, once, on the first
``serve``/``init`` (§2.9). Idempotent (a ``config.toml.v05.bak`` already there means it already
ran) and offline: nothing here calls ``PinnedFetch`` or an installer.
"""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Any, Optional

from omnia_infer.home.migration.legacy_home import LegacyHome

if TYPE_CHECKING:
    from omnia_infer.catalog import ModelCatalog
    from omnia_infer.catalog.offer import BackendResolver
    from omnia_infer.config.sections.managed import ModelChoice as LegacyModelChoice
    from omnia_infer.environment import Environment
    from omnia_infer.home import DevicesStore, HomeLayout, SelectionStore
    from omnia_infer.install import InstallRecord, ModelLibrary

#: What 0.5 called the engine that runs a text model (D6 hides it from everyone but migration,
#: which must write an ``InstallRecord`` entry under its real name).
_TEXT_ENGINE = "llamacpp"
_STT_ENGINE = "faster_whisper"


class HomeMigrationV05:
    def __init__(self, home: "HomeLayout", selection_store: "SelectionStore",
                devices_store: "DevicesStore", install_record: "InstallRecord",
                model_library: "ModelLibrary", catalog: "ModelCatalog",
                backend_resolver: "BackendResolver", server_version: str) -> None:
        self.home = home
        self.selection_store = selection_store
        self.devices_store = devices_store
        self.install_record = install_record
        self.model_library = model_library
        self.catalog = catalog
        self.backend_resolver = backend_resolver
        self.server_version = server_version

    def run(self, env: "Environment") -> bool:
        """Migrate this home once; whether it did anything (False: nothing pre-0.6 was there,
        or it already ran)."""
        legacy = LegacyHome(self.home.root)
        if not legacy.is_pre_06():
            return False
        backup = legacy.config_file.parent / (legacy.config_file.name + ".v05.bak")
        if backup.exists():
            return False  # already migrated; the backup is the one durable marker
        config = legacy.load()
        shutil.copy2(legacy.config_file, backup)
        self._migrate_selection(config, env)
        self._adopt_llama_cpp(legacy)
        self._adopt_faster_whisper(legacy, config, env)
        return True

    def _migrate_selection(self, config, env: "Environment") -> None:
        managed = config.managed
        if managed is not None:
            text, stt = managed.text, managed.stt
        else:
            text, stt = self._selection_of_a_03_home(config), ()
        table: dict[str, Any] = {}
        if text is not None:
            table["text"] = {"model": text.model, "mode": text.mode}
        if stt:
            # 0.5 never ran faster-whisper's GPU mode on anything but CUDA; a GPU choice
            # elsewhere is what 0.5 actually served on the CPU (§2.9).
            cuda = env.platform.accelerator == "cuda"
            table["stt"] = [{"model": c.model, "mode": c.mode if cuda else "cpu"} for c in stt]
        self.selection_store.write(table)

    @staticmethod
    def _selection_of_a_03_home(config) -> Optional["LegacyModelChoice"]:
        """0.3 (omnia-llm) wrote plain ``[[models]]``, no ``[managed]``: its one text model, in
        the mode its ``[devices]`` probe names (``cpu``, else ``gpu``)."""
        from omnia_infer.config.sections.managed import ModelChoice as LegacyModelChoice

        models = config.models_of("text")
        if not models:
            return None
        mode = "cpu" if config.devices.probe == "cpu" else "gpu"
        return LegacyModelChoice(models[0].id, mode)

    def _adopt_llama_cpp(self, legacy: LegacyHome) -> None:
        binary = legacy.llama_cpp_binary()
        if binary is not None:
            self.devices_store.set_operator_binary(_TEXT_ENGINE, str(binary))

    def _adopt_faster_whisper(self, legacy: LegacyHome, config, env: "Environment") -> None:
        if not legacy.gateway_has_faster_whisper():
            return  # not installed there either; a `prepare` installs it fresh, as normal
        modes = ("cpu", "gpu") if env.platform.accelerator == "cuda" else ("cpu",)
        self.install_record.adopt(_STT_ENGINE, modes, self.server_version, env="gateway")
        for model_id in self._selected_stt_ids(config):
            if not legacy.whisper_weights_present(model_id):
                continue  # selected, but its files are gone too; prepare+fetch as normal
            weights_mib = self._adopt_weights_in_place(legacy, model_id)
            self.model_library.mark_weights(model_id, present=True, weights_mib=weights_mib)
            for mode in modes:
                self.model_library.mark_prepared(model_id, mode, _STT_ENGINE)

    @staticmethod
    def _selected_stt_ids(config) -> list[str]:
        managed = config.managed
        if managed is not None:
            return [choice.model for choice in managed.stt]
        return [m.id for m in config.models_of("stt")]  # a 0.3 home, if it named one by hand

    def _adopt_weights_in_place(self, legacy: LegacyHome, model_id: str) -> int:
        """0.5's own ``.model-cache/whisper/<id>/`` hard-linked into 0.6's own
        ``models/stt/<id>/`` — the same bytes, reachable from both paths; nothing downloaded,
        nothing moved (§2.9)."""
        old_dir = legacy.root / ".model-cache" / "whisper" / model_id
        new_dir = self.home.model_dir("stt", model_id)
        total = 0
        for source in old_dir.rglob("*"):
            if not source.is_file():
                continue
            target = new_dir / source.relative_to(old_dir)
            total += source.stat().st_size
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)  # cross-device fallback; same disk in practice
        return round(total / 1_000_000)
