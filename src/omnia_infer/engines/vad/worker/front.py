"""``ActivityFront``: ``POST /v1/audio/activity``, one multipart call per chunk of a recording."""

from __future__ import annotations

import json

from omnia_infer.core.multipart_form import FormError, MultipartForm
from omnia_infer.engines.vad.worker.sessions import ActivitySessions
from omnia_infer.engines.worker.server import RequestError

#: The one route the worker answers.
ROUTE = "/v1/audio/activity"


class ActivityFront:
    """The worker's HTTP front: ``POST /v1/audio/activity`` to the :class:`ActivitySessions`."""

    def __init__(self, sessions: ActivitySessions) -> None:
        self.sessions = sessions

    def ready(self) -> bool:
        return self.sessions.detector.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        if method != "POST" or path.rstrip("/") != ROUTE:
            raise RequestError(f"no route for {method} {path}")
        if not self.ready():
            raise RequestError("the voice-activity model is still loading")
        content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        try:
            reply = self.sessions.handle(MultipartForm.parse(content_type, body))
        except FormError as exc:
            raise RequestError(str(exc)) from exc
        return 200, json.dumps(reply).encode("utf-8"), "application/json"
