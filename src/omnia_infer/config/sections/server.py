"""``[server]``: where the gateway listens, and its timers."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8721
    #: Minutes with no request before a model is stopped and its device handed back. The
    #: default only: a client may override it at runtime (``PUT /settings``).
    idle_timeout_minutes: float = 30.0
    reaper_interval_seconds: float = 20.0
    #: The 1-minute load average per CPU at or above which the host's CPU counts as busy when a
    #: model starts: the model then starts with its ``when_cpu_busy`` settings.
    cpu_busy_load: float = 0.7

    @property
    def idle_timeout_seconds(self) -> float:
        return self.idle_timeout_minutes * 60.0
