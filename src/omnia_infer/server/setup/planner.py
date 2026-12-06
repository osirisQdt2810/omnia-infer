"""What a setup job fetches for a selection, once it is known to run here and fit the disk."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from omnia_infer.devices import Reason, Support
from omnia_infer.managed import (
    Capabilities,
    DiskFull,
    Installer,
    ManagedHome,
    ModeRefused,
    Selection,
)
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
        """What the job fetches for ``selection``, after checking that each model's mode runs
        here and that it fits the disk: the llama.cpp build of the text model's mode, the CUDA
        libraries when a speech model runs on CUDA, and each model.

        Raises:
            SetupRefused: ``unsupported_mode`` or ``engine_unusable`` naming the model's kind,
                ``unknown_model``, ``wrong_kind``, ``engine_missing`` (400), ``disk_full`` (507).
            FetchError, KeyError: nothing is pinned for this machine.
        """
        capabilities = self._capabilities()
        try:
            supports = capabilities.supports(selection.modes())
        except ModeRefused as exc:
            # A llama-server that cannot run is refused here, before anything is downloaded:
            # fetched anyway, the models would fail at their first start, gigabytes later.
            code = "engine_unusable" if exc.support.reason_code in (
                Reason.GLIBC_TOO_OLD, Reason.ENGINE_UNUSABLE) else "unsupported_mode"
            raise SetupRefused(code, str(exc)) from None
        for kind, choice in selection.choices:
            try:
                pin = capabilities.catalog.get(choice.model)
            except KeyError as exc:
                raise SetupRefused("unknown_model", exc.args[0]) from None
            if pin.kind != kind:
                raise SetupRefused("wrong_kind", f"{choice.model!r} is a {pin.kind} model, not "
                                   f"a {kind} model")
        if selection.stt and not capabilities.speech:
            raise SetupRefused("engine_missing", "speech recognition is not installed on this "
                               "server: install omnia-infer with its `stt` extra")
        installer = self._installer()
        fetches = []
        if selection.text is not None:
            backend = supports[selection.text.mode].backend
            server = capabilities.servers.choose(backend)
            if server.fetches and installer.engine_bytes(backend):
                build = installer.build(backend)
                fetches.append(Fetch("engine", f"llama.cpp {backend}",
                                     sum(a.size for a in build.assets),
                                     installer.engine_bytes(backend),
                                     lambda progress: installer.engine(backend, progress)))
        on_cuda = any(c.mode == "gpu" for c in selection.stt) and supports.get(
            "gpu", Support.absent()).backend == "cuda"
        if (on_cuda and installer.cuda_libs.find(installer.host) is not None
                and installer.gpu_libs_bytes()):
            libs = installer.gpu_libs_pin()
            fetches.append(Fetch("gpu_libs", "CUDA libraries", libs.size,
                                 installer.gpu_libs_bytes(), installer.gpu_libs))
        for _kind, choice in selection.choices:
            missing = installer.model_bytes(choice.model)
            if missing:
                fetches.append(Fetch("model", choice.model, missing, missing,
                                     lambda progress, m=choice.model: installer.model(m,
                                                                                     progress)))
        try:
            installer.disk.require(self.home.root, sum(f.disk for f in fetches))
        except DiskFull as exc:
            raise SetupRefused("disk_full", str(exc), 507) from None
        return fetches
