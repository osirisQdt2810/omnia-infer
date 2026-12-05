"""The setup API: choose a managed home's mode and models over HTTP, fetch what they need, and
serve them, without a restart.

``PUT /setup`` (an admin token) takes ``{"mode"?, "text"?, "stt"?, "load"?}``: an omitted key
keeps the current choice, ``""`` or ``[]`` clears it. :meth:`SetupService.request` validates it
against the capabilities, refuses what cannot be done with a stable code, and otherwise starts
ONE job that:

1. fetches what is missing: the llama.cpp build for the mode (when a text model is chosen and the
   home runs a prebuilt build, not a llama-server of its own), the CUDA libraries (GPU mode on
   CUDA with a speech model), and each model's files, with progress;
2. writes the home's config (``ManagedInit``, keeping the gateway's port and tuning) and swaps
   the gateway onto it (:meth:`~omnia_infer.server.serving.gateway.Gateway.reconfigure`);
3. with ``load``, starts the chosen models and waits until they answer.

The config file is the truth: a restarted server serves what was chosen last. Two setups never
run at once (``busy``); a cancel ends the download in progress and leaves the config as it was.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import tarfile
import zipfile
from typing import Any, Callable, Optional

from omnia_infer.config import MODES, AppConfig, ConfigError
from omnia_infer.devices import Reason
from omnia_infer.managed import (
    Capabilities,
    DiskFull,
    FetchError,
    Installer,
    ManagedHome,
    ManagedInit,
    UnsafeArchive,
)
from omnia_infer.managed.init import Selection
from omnia_infer.managed.llama_server import EngineUnusable
from omnia_infer.server.serving.gateway import DrainTimeout, Gateway
from omnia_infer.server.setup.job import JobState, SetupCancelled, SetupJob


class SetupRefused(Exception):
    """A setup request that is not started: a stable ``code``, an English message, and the
    HTTP status to answer with."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class LoadFailed(RuntimeError):
    """A chosen model did not start once the config was applied."""


@dataclasses.dataclass(frozen=True)
class Fetch:
    """One thing a job downloads: what it is, its bytes, and how to get it."""

    step: str
    name: str
    download: int
    disk: int
    run: Callable[[Callable[[str], Any]], Any]


#: How often a job looks at the models it is waiting to start.
_LOAD_POLL_SECONDS = 0.5


class SetupService:
    """The setup API's state and its one job at a time."""

    def __init__(self, gateway: Gateway, home: ManagedHome,
                 capabilities: Callable[[], Capabilities],
                 installer: Callable[[], Installer],
                 init: Callable[[Capabilities], ManagedInit] = ManagedInit) -> None:
        self.gateway = gateway
        self.home = home
        self._capabilities = capabilities
        self._installer = installer
        self._init = init
        self.job = SetupJob()
        self._task: Optional[asyncio.Task] = None

    # --- the API -------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """``GET /setup``: what is served, and the last (or running) job."""
        return {"selection": self.selection(), "job": self.job.to_dict()}

    def selection(self) -> dict[str, Any]:
        config = self.gateway.config
        if config.managed is not None:
            return Selection(config.managed.mode, config.managed.text,
                             config.managed.stt).to_dict()
        texts = [m.id for m in config.models_of("text")]
        return {"mode": self.gateway.mode, "text": texts[0] if texts else "",
                "stt": [m.id for m in config.models_of("stt")]}

    async def request(self, body: Any) -> dict[str, Any]:
        """``PUT /setup``: validate, then start the job; its status at once.

        Raises:
            SetupRefused: ``not_managed``/``busy`` (409), ``bad_request``, ``unsupported_mode``,
                ``engine_unusable``, ``unknown_model``, ``wrong_kind``, ``engine_missing`` (400),
                ``disk_full`` (507).
        """
        if self.gateway.config.managed is None:
            raise SetupRefused("not_managed", "this server's models are set in its config "
                               "file; the setup API changes a managed home only", 409)
        if self.job.running:
            raise SetupRefused("busy", "a setup is already running; poll GET /setup", 409)
        selection, load = self._asked(body)
        # Probing runs tools (nvidia-smi) and reads the disk: off the event loop.
        try:
            fetches = await asyncio.to_thread(self._plan, selection)
        except (FetchError, KeyError) as exc:  # nothing pinned for this machine, say
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise SetupRefused("unavailable", message) from None
        if self.job.running:  # another request started one while this one was planning
            raise SetupRefused("busy", "a setup is already running; poll GET /setup", 409)
        self.job = SetupJob.start({**selection.to_dict(), "load": load},
                                  sum(f.download for f in fetches))
        self._task = asyncio.create_task(self._run(self.job, selection, fetches, load))
        return self.status()

    def cancel(self) -> dict[str, Any]:
        """``DELETE /setup/job``: end the running job's download; the config stays as it was.

        Raises:
            SetupRefused: ``no_job`` (409) when none is running, ``too_late`` (409) once its
                downloads are done.
        """
        if not self.job.running:
            raise SetupRefused("no_job", "no setup is running", 409)
        if self.job.state != JobState.FETCHING:
            # Past the downloads the new config is being put in place: stopping half-way would
            # leave the server in neither setup.
            raise SetupRefused("too_late", "the setup has finished downloading and is being "
                               "applied; it can no longer be cancelled", 409)
        self.job.cancel()
        return self.status()

    async def shutdown(self) -> None:
        """End a running job (the server is stopping): its download is cancelled, and a job past
        it is stopped where it is, before the gateway stops the models."""
        task = self._task
        if task is None or task.done():
            return
        self.job.cancel()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def wait(self) -> None:
        """Until the running job, if any, has ended (for tests and shutdown)."""
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)

    # --- validating ----------------------------------------------------------------------------
    def _asked(self, body: Any) -> tuple[Selection, bool]:
        if not isinstance(body, dict) or set(body) - {"mode", "text", "stt", "load"}:
            raise SetupRefused("bad_request", 'the body must be {"mode"?: "cpu"|"gpu", '
                               '"text"?: "<id>"|"", "stt"?: ["<id>", ...], "load"?: true}')
        current = self.gateway.config.managed
        assert current is not None
        mode = body.get("mode", current.mode)
        text = body.get("text", current.text)
        stt = body.get("stt", list(current.stt))
        load = body.get("load", True)
        if mode not in MODES:
            raise SetupRefused("bad_request", f'"mode" must be one of {", ".join(MODES)}')
        if not isinstance(text, str):
            raise SetupRefused("bad_request", '"text" must be a model id, or "" for none')
        if not isinstance(stt, list) or not all(isinstance(i, str) and i for i in stt):
            raise SetupRefused("bad_request", '"stt" must be a list of model ids')
        if not isinstance(load, bool):
            raise SetupRefused("bad_request", '"load" must be true or false')
        return Selection(mode, text, tuple(dict.fromkeys(stt))), load

    def _plan(self, selection: Selection) -> list[Fetch]:
        """What the job fetches for ``selection``, after checking it can run here and fits the
        disk."""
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

    # --- the job -------------------------------------------------------------------------------
    async def _run(self, job: SetupJob, selection: Selection, fetches: list[Fetch],
                   load: bool) -> None:
        """Fetch, apply, load; every failure ends the job with its code, never raises."""
        try:
            for fetch in fetches:
                job.begin(JobState.FETCHING, fetch.step, fetch.name)
                await asyncio.to_thread(fetch.run, job.progress)
            if job.cancelled:
                raise SetupCancelled()
            job.begin(JobState.APPLYING, "apply")
            previous = await asyncio.to_thread(self._saved)
            config = await asyncio.to_thread(self._apply, selection)
            try:
                await self.gateway.reconfigure(config)
            except BaseException:
                # Not swapped in: the file goes back to what is served, or a restart would
                # bring up a setup the API reported as not applied.
                await asyncio.to_thread(self._restore, previous)
                raise
            if load and config.models:
                job.begin(JobState.LOADING, "load", ", ".join(m.id for m in config.models))
                await self._load(config)
            job.finish(JobState.DONE)
        except SetupCancelled:
            job.finish(JobState.CANCELLED, "the setup was cancelled; nothing was changed",
                       "cancelled")
        except DiskFull as exc:
            job.finish(JobState.FAILED, str(exc), "disk_full")
        except EngineUnusable as exc:  # the installer's own glibc check (the plan's comes first)
            job.finish(JobState.FAILED, str(exc), "engine_unusable")
        except (FetchError, UnsafeArchive, zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
            # An OSError while the config is written is the home's disk, not a download.
            code = "apply_failed" if job.state == JobState.APPLYING else "fetch_failed"
            job.finish(JobState.FAILED, str(exc) or type(exc).__name__, code)
        except ConfigError as exc:
            job.finish(JobState.FAILED, str(exc), "apply_failed")
        except DrainTimeout as exc:
            job.finish(JobState.FAILED, str(exc), "drain_timeout")
        except LoadFailed as exc:
            job.finish(JobState.FAILED, str(exc), "load_failed")
        except Exception as exc:  # noqa: BLE001 - boundary: the job reports, the loop goes on
            job.finish(JobState.FAILED, f"{type(exc).__name__}: {exc}", "failed")
        finally:
            if job.running:  # cancelled as the server stops: never left looking busy
                job.finish(JobState.CANCELLED, "the server stopped during the setup",
                           "cancelled")

    def _saved(self) -> Optional[bytes]:
        """The home's config as it is now, to put back if the swap fails."""
        try:
            return self.home.config_file.read_bytes()
        except FileNotFoundError:
            return None

    def _restore(self, saved: Optional[bytes]) -> None:
        """Put the home's config back as :meth:`_saved` found it (atomically)."""
        target = self.home.config_file
        if saved is None:
            target.unlink(missing_ok=True)
            return
        staged = target.with_name(target.name + ".restore")
        staged.write_bytes(saved)
        os.replace(staged, target)

    def _apply(self, selection: Selection) -> AppConfig:
        init = self._init(self._capabilities())
        path = init.write(self.home, selection, None, keep=True)
        return AppConfig.load(path, home=self.home.root)

    async def _load(self, config: AppConfig) -> None:
        """Start every chosen model and wait until each answers its health check, or one
        fails. A model counts as up only once it has finished starting, not once its process
        is launched."""
        manager = self.gateway.manager
        manager.warm(sorted({m.kind for m in config.models}))
        while True:
            await asyncio.sleep(_LOAD_POLL_SECONDS)
            states = manager.status()
            failed = [(engine_id, manager.warm_failures.get(engine_id, "it stopped"))
                      for engine_id, state in states.items()
                      if not state["running"] and not state["starting"]]
            if failed:
                raise LoadFailed("; ".join(f"{i} did not start: {why}" for i, why in failed))
            if all(state["running"] and not state["starting"] for state in states.values()):
                return
