"""Carrying out one setup job: fetch, apply (swap the gateway onto the new config), load.

The config file is the truth: a restarted server serves what was chosen last. A swap that does
not happen puts the file back as it was; every failure ends the job with a stable code.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import tarfile
import zipfile
from typing import Callable, Optional

from omnia_infer.config import AppConfig, ConfigError
from omnia_infer.managed import (
    Capabilities,
    DiskFull,
    EngineUnusable,
    FetchError,
    ManagedHome,
    ManagedInit,
    Selection,
    UnsafeArchive,
)
from omnia_infer.server.serving.gateway import DrainTimeout, Gateway
from omnia_infer.server.setup.errors import LoadFailed
from omnia_infer.server.setup.job import JobState, SetupCancelled, SetupJob
from omnia_infer.server.setup.planner import Fetch

#: How often a job looks at the models it is waiting to start.
_LOAD_POLL_SECONDS = 0.5


@dataclasses.dataclass(frozen=True)
class JobFailure:
    """How one kind of exception ends a job: its error code, and how its message reads."""

    types: tuple[type[BaseException], ...]
    code: str
    #: The code instead while the config is being applied: an OSError there is the home's disk.
    applying_code: str = ""
    #: An exception with no message is named by its type.
    named_when_empty: bool = False

    def describe(self, exc: BaseException, state: str) -> tuple[str, str]:
        """The job's ``error`` and ``error_code`` for ``exc``, raised in ``state``."""
        message = (str(exc) or type(exc).__name__) if self.named_when_empty else str(exc)
        applying = self.applying_code and state == JobState.APPLYING
        return message, self.applying_code if applying else self.code


#: The first entry whose types match decides; DiskFull comes before FetchError, its base.
FAILURES = (
    JobFailure((DiskFull,), "disk_full"),
    # The installer's own glibc check (the planner's comes first).
    JobFailure((EngineUnusable,), "engine_unusable"),
    JobFailure((FetchError, UnsafeArchive, zipfile.BadZipFile, tarfile.TarError, OSError),
               "fetch_failed", applying_code="apply_failed", named_when_empty=True),
    JobFailure((ConfigError,), "apply_failed"),
    JobFailure((DrainTimeout,), "drain_timeout"),
    JobFailure((LoadFailed,), "load_failed"),
)


class SetupRunner:
    """Runs a planned job against the gateway and the home's config."""

    def __init__(self, gateway: Gateway, home: ManagedHome,
                 capabilities: Callable[[], Capabilities],
                 init: Callable[[Capabilities], ManagedInit]) -> None:
        self.gateway = gateway
        self.home = home
        self._capabilities = capabilities
        self._init = init

    async def run(self, job: SetupJob, selection: Selection, fetches: list[Fetch],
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
        except Exception as exc:  # noqa: BLE001 - boundary: the job reports, the loop goes on
            job.finish(JobState.FAILED, *self._failure(exc, job.state))
        finally:
            if job.running:  # cancelled as the server stops: never left looking busy
                job.finish(JobState.CANCELLED, "the server stopped during the setup",
                           "cancelled")

    @staticmethod
    def _failure(exc: Exception, state: str) -> tuple[str, str]:
        for failure in FAILURES:
            if isinstance(exc, failure.types):
                return failure.describe(exc, state)
        return f"{type(exc).__name__}: {exc}", "failed"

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
