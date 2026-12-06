"""``SettingsService``: idle timeouts and the request queue's policy (``GET``/``PUT
/admin/settings``), kept in ``state/settings.json`` across a restart."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from omnia_infer_client.schemas.admin.settings import IdlePolicy, QueuePolicy, ServerSettings


class SettingsService:
    def __init__(self, path: Path, default: ServerSettings = None) -> None:  # noqa: RUF013
        self.path = path
        self._default = default or ServerSettings()
        self._settings = self._read()

    def get(self) -> ServerSettings:
        return self._settings

    def update(self, settings: ServerSettings) -> ServerSettings:
        self._settings = settings
        self._write(settings)
        return self._settings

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
