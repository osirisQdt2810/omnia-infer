"""``SettingsService``: idle timeouts and the request queue's policy (``GET``/``PUT
/admin/settings``), kept in ``state/settings.json`` across a restart."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from omnia_infer_client.schemas.admin.settings import IdlePolicy, QueuePolicy, ServerSettings

from omnia_infer.core.errors import BadRequest

#: ``PUT /admin/settings`` (and its 0.5 alias, ``PUT /settings``) is reachable with any token
#: (0.5's own rule); an idle timeout outside this range is a real hazard, not a preference — 0
#: stops every model at the next idle check (a use-only key's own denial of service), and the
#: reaper only ever runs once a minute anyway.
_MIN_IDLE_MINUTES = 1.0
_MAX_IDLE_MINUTES = 1440.0


class SettingsService:
    def __init__(self, path: Path, default: ServerSettings = None) -> None:  # noqa: RUF013
        self.path = path
        self._default = default or ServerSettings()
        self._settings = self._read()

    def get(self) -> ServerSettings:
        return self._settings

    def update(self, settings: ServerSettings) -> ServerSettings:
        """Raises :class:`~omnia_infer.server.services.failures.BadRequest` for an idle timeout
        outside 1..1440 minutes — the whole ``[idle]`` table, nothing applied otherwise."""
        self._check_minutes("idle_timeout_minutes", settings.idle.minutes)
        for device, minutes in settings.idle.by_device.items():
            self._check_minutes(f"idle_timeout_minutes (device={device!r})", minutes)
        self._settings = settings
        self._write(settings)
        return self._settings

    @staticmethod
    def _check_minutes(where: str, minutes: float) -> None:
        if not _MIN_IDLE_MINUTES <= minutes <= _MAX_IDLE_MINUTES:
            raise BadRequest(f"{where} must be {_MIN_IDLE_MINUTES:.0f}..{_MAX_IDLE_MINUTES:.0f}, "
                             f"not {minutes!r}")

    def idle_timeout_seconds_on(self, device: str) -> float:
        minutes = self._settings.idle.by_device.get(device, self._settings.idle.minutes)
        return minutes * 60.0

    def _read(self) -> ServerSettings:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return self._default
        idle = IdlePolicy(**data.get("idle", {}))
        queue = QueuePolicy(**data.get("queue", {}))
        return ServerSettings(idle=idle, queue=queue)

    def _write(self, settings: ServerSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(settings)), encoding="utf-8")
        os.replace(tmp, self.path)
