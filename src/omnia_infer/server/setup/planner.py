"""What a setup job fetches for a selection, once it is known to run here and fit the disk."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from omnia_infer.devices import Reason
from omnia_infer.managed import Capabilities, DiskFull, Installer, ManagedHome, Selection
from omnia_infer.server.setup.errors import SetupRefused


@dataclasses.dataclass(frozen=True)
class Fetch:
    """One thing a job downloads: what it is, its bytes, and how to get it."""

    step: str
    name: str
    download: int
    disk: int
    run: Callable[[Callable[[str], Any]], Any]


class SetupPlanner:
    """Checks a selection against this machine, and lists what is missing for it."""

    def __init__(self, home: ManagedHome, capabilities: Callable[[], Capabilities],
                 installer: Callable[[], Installer]) -> None:
        self.home = home
        self._capabilities = capabilities
        self._installer = installer

    def plan(self, selection: Selection) -> list[Fetch]:
        """What the job fetches for ``selection``, after checking it can run here and fits the
        disk.

        Raises:
            SetupRefused: ``unsupported_mode``, ``engine_unusable``, ``unknown_model``,
                ``wrong_kind``, ``engine_missing`` (400), ``disk_full`` (507).
            FetchError, KeyError: nothing is pinned for this machine.
        """
        capabilities = self._capabilities()
        support = capabilities.support(selection.mode)
        if not support.supported:
            # A llama-server that cannot run is refused here, before anything is downloaded:
            # fetched anyway, the models would fail at their first start, gigabytes later.
            code = "engine_unusable" if support.reason_code in (
                Reason.GLIBC_TOO_OLD, Reason.ENGINE_UNUSABLE) else "unsupported_mode"
            raise SetupRefused(code, f"{selection.mode} mode cannot run here: "
                               f"{support.reason} [{support.reason_code}]")
        wanted = ([(selection.text, "text")] if selection.text else []) + [
            (model_id, "stt") for model_id in selection.stt]
        for model_id, kind in wanted:
            try:
                pin = capabilities.catalog.get(model_id)
            except KeyError as exc:
                raise SetupRefused("unknown_model", exc.args[0]) from None
            if pin.kind != kind:
                raise SetupRefused("wrong_kind", f"{model_id!r} is a {pin.kind} model, not a "
                                   f"{kind} model")
        if selection.stt and not capabilities.speech:
            raise SetupRefused("engine_missing", "speech recognition is not installed on this "
                               "server: install omnia-infer with its `stt` extra")
        installer = self._installer()
        fetches = []
        server = capabilities.servers.choose(support.backend)
        if selection.text and server.fetches and installer.engine_bytes(support.backend):
            build = installer.build(support.backend)
            fetches.append(Fetch("engine", f"llama.cpp {support.backend}",
                                 sum(a.size for a in build.assets),
                                 installer.engine_bytes(support.backend),
                                 lambda progress: installer.engine(support.backend, progress)))
        if (selection.stt and support.backend == "cuda"
                and installer.cuda_libs.find(installer.host) is not None
                and installer.gpu_libs_bytes()):
            libs = installer.gpu_libs_pin()
            fetches.append(Fetch("gpu_libs", "CUDA libraries", libs.size,
                                 installer.gpu_libs_bytes(), installer.gpu_libs))
        for model_id, _kind in wanted:
            missing = installer.model_bytes(model_id)
            if missing:
                fetches.append(Fetch("model", model_id, missing, missing,
                                     lambda progress, m=model_id: installer.model(m, progress)))
        try:
            installer.disk.require(self.home.root, sum(f.disk for f in fetches))
        except DiskFull as exc:
            raise SetupRefused("disk_full", str(exc), 507) from None
        return fetches
