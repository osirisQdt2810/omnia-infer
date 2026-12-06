"""Settings a client may change while the gateway runs, kept in ``state/settings.json``.

Today that is the idle timeout. The config file's ``[server] idle_timeout_minutes`` is the
default; a value set over HTTP overrides it and survives a restart. Since 0.5 it may also be set
for the models on one kind of device alone (``"device": "gpu"`` or ``"cpu"``): a text model on
the GPU can hand it back after ten minutes while a speech model on the CPU stays up. A missing
file means the default; an unreadable one is logged and means the default too, never a gateway
that will not start.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from omnia_infer.config import AppConfig

log = logging.getLogger(__name__)

#: The range a client may set, in minutes: at least one, at most a day.
MIN_IDLE_MINUTES = 1
MAX_IDLE_MINUTES = 1440
#: The kinds of device a timeout may be set for alone.
DEVICES = ("cpu", "gpu")
_KEY = "idle_timeout_minutes"
#: The per-device overrides, in the file and in ``GET /settings``.
_DEVICE_KEY = "device_idle_timeout_minutes"
_RANGE = f'"{_KEY}" must be a number between {MIN_IDLE_MINUTES} and {MAX_IDLE_MINUTES}'


def _valid_minutes(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and MIN_IDLE_MINUTES <= value <= MAX_IDLE_MINUTES)


class RuntimeSettings:
    """The idle timeout in force: the config default, or the override a client last set, and
    per kind of device (``cpu``, ``gpu``) where one was set for it alone."""

    def __init__(self, path: Path, default_idle_timeout_minutes: float) -> None:
        self._path = path
        self._default = default_idle_timeout_minutes
        self._minutes, self._by_device = self._read()

    @classmethod
    def from_config(cls, config: AppConfig) -> "RuntimeSettings":
        return cls(config.paths.settings_file, config.server.idle_timeout_minutes)

    @property
    def idle_timeout_minutes(self) -> float:
        """Every model's, unless one was set for its kind of device alone."""
        return self._minutes

    @property
    def idle_timeout_seconds(self) -> float:
        return self._minutes * 60.0

    def idle_timeout_minutes_on(self, device: str) -> float:
        """The timeout of the models on ``device`` (``cpu`` or ``gpu``)."""
        return self._by_device.get(device, self._minutes)

    def idle_timeout_seconds_on(self, device: str) -> float:
        return self.idle_timeout_minutes_on(device) * 60.0

    def to_dict(self) -> dict:
        """What ``GET /settings`` answers: the timeout, its default, and each device's."""
        return {_KEY: self._minutes, "default_idle_timeout_minutes": self._default,
                _DEVICE_KEY: {d: self.idle_timeout_minutes_on(d) for d in DEVICES}}

    def update(self, body: Any) -> None:
        """Apply and persist ``{"idle_timeout_minutes": N}``: every model's timeout, any set
        for one device alone dropped; or with ``"device": "cpu"|"gpu"``, that device's alone.

        Raises:
            ValueError: for anything else — another key, a missing one, N not a number in
                range, another device — with a message naming the range. Nothing is changed then.
        """
        if (not isinstance(body, dict) or _KEY not in body or set(body) - {_KEY, "device"}
                or not _valid_minutes(body[_KEY]) or body.get("device", "cpu") not in DEVICES):
            raise ValueError(f'the body must be {{"{_KEY}": N}}, or with "device": "cpu" or '
                             f'"gpu" for the models on that device alone: {_RANGE}')
        if "device" in body:
            minutes, by_device = self._minutes, {**self._by_device, body["device"]: body[_KEY]}
        else:
            minutes, by_device = body[_KEY], {}
        self._write(minutes, by_device)
        self._minutes, self._by_device = minutes, by_device

    def _read(self) -> tuple[float, dict[str, float]]:
        try:
            raw = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return self._default, {}
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if isinstance(data, dict) and _valid_minutes(data.get(_KEY)):
            devices = data.get(_DEVICE_KEY)
            devices = devices if isinstance(devices, dict) else {}
            return data[_KEY], {device: minutes for device, minutes in devices.items()
                                if device in DEVICES and _valid_minutes(minutes)}
        log.warning("%s is unreadable or out of range; using the config's idle timeout (%s min)",
                    self._path, self._default)
        return self._default, {}

    def _write(self, minutes: float, by_device: dict[str, float]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        data: dict[str, Any] = {_KEY: minutes}
        if by_device:  # without, the file 0.4 wrote
            data[_DEVICE_KEY] = by_device
        # 0600 from creation, then an atomic rename: never readable by others, never half-written.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(tmp, self._path)
