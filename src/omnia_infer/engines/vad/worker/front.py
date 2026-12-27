"""``ActivityFront``: ``POST /v1/audio/activity``, one multipart call per chunk of a recording."""

from __future__ import annotations

from typing import Mapping

from omnia_infer.engines.vad.worker.base import VoiceDetector
from omnia_infer.engines.vad.worker.sessions import ActivitySessions
from omnia_infer.engines.worker.server import Front, Reply, as_json


class ActivityFront(Front):
    def __init__(self, worker: VoiceDetector) -> None:
        super().__init__(worker)
        self.sessions = ActivitySessions(worker.model_id, worker)

    def routes(self):
        return {"POST /v1/audio/activity": self.activity}

    def activity(self, headers: Mapping[str, str], body: bytes) -> Reply:
        return as_json(self.sessions.handle(self.form(headers, body)))
