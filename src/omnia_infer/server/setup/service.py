"""The setup API: choose a managed home's mode and models over HTTP, fetch what they need, and
serve them, without a restart.

``PUT /setup`` (an admin token) takes ``{"mode"?, "text"?, "stt"?, "load"?}``: an omitted key
keeps the current choice, ``""`` or ``[]`` clears it (:class:`~.request.SetupRequest`).
:meth:`SetupService.request` validates it against the capabilities, refuses what cannot be done
with a stable code (:class:`~.planner.SetupPlanner`), and otherwise starts ONE job
(:class:`~.runner.SetupRunner`) that:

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
from typing import Any, Callable, Optional

from omnia_infer.managed import (
    Capabilities,
    FetchError,
    Installer,
    ManagedHome,
    ManagedInit,
    Selection,
)
from omnia_infer.server.serving.gateway import Gateway
from omnia_infer.server.setup.errors import SetupRefused
from omnia_infer.server.setup.job import JobState, SetupJob
from omnia_infer.server.setup.planner import SetupPlanner
from omnia_infer.server.setup.request import SetupRequest
from omnia_infer.server.setup.runner import SetupRunner


class SetupService:
    """The setup API's state and its one job at a time."""

    def __init__(self, gateway: Gateway, home: ManagedHome,
                 capabilities: Callable[[], Capabilities],
                 installer: Callable[[], Installer],
                 init: Callable[[Capabilities], ManagedInit] = ManagedInit) -> None:
        self.gateway = gateway
        self.home = home
        self.planner = SetupPlanner(home, capabilities, installer)
        self.runner = SetupRunner(gateway, home, capabilities, init)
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
        current = self.gateway.config.managed
        if current is None:
            raise SetupRefused("not_managed", "this server's models are set in its config "
                               "file; the setup API changes a managed home only", 409)
        if self.job.running:
            raise SetupRefused("busy", "a setup is already running; poll GET /setup", 409)
        asked = SetupRequest.parse(body, current)
        # Probing runs tools (nvidia-smi) and reads the disk: off the event loop.
        try:
            fetches = await asyncio.to_thread(self.planner.plan, asked.selection)
        except (FetchError, KeyError) as exc:  # nothing pinned for this machine, say
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise SetupRefused("unavailable", message) from None
        if self.job.running:  # another request started one while this one was planning
            raise SetupRefused("busy", "a setup is already running; poll GET /setup", 409)
        self.job = SetupJob.start({**asked.selection.to_dict(), "load": asked.load},
                                  sum(f.download for f in fetches))
        self._task = asyncio.create_task(
            self.runner.run(self.job, asked.selection, fetches, asked.load))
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
