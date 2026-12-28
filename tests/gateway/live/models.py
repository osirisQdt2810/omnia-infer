"""Models that follow a live recording, by script: each is the last step of a real pipeline
(``way``), and keeps every call that reached it (``calls``).

    Transcriber  ``POST /v1/audio/stream``, and a final model's transcription
    Listener     ``POST /v1/audio/activity``
"""

from __future__ import annotations

import abc
from typing import Any

import httpx

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.gateway.pipeline.exchange import Forwarded
from tests.fakes.asking import way_to


class _Model(abc.ABC):
    def __init__(self, ref: ModelRef, refuse: str) -> None:
        self.ref, self.refuse = ref, refuse
        self.calls: list[dict[str, Any]] = []
        self.received = 0
        self.way = way_to(self, self)

    def resolve(self, _kind: str, _model_id: str, _mode: Any) -> ModelRef:
        return self.ref

    def ensure(self, ref: ModelRef) -> None:
        assert ref == self.ref

    async def __call__(self, exchange, onward=None) -> Forwarded:
        call = exchange.call
        headers = {k.lower(): v for k, v in call.headers.items()}
        form = MultipartForm.parse(headers["content-type"], call.body)
        self.calls.append({"path": call.path, "kind": call.kind, "op": form.get("op"),
                           "form": form, "headers": headers})
        if form.get("op") and form.get("op") == self.refuse:
            return self._reply(400, {"error": {"message": f"{self.refuse} refused"}})
        self.received += len(form.files.get("file", b""))
        return self._reply(200, self._answered(form))

    def _seconds(self, form: MultipartForm) -> float:
        return self.received / 2 / int(form.get("sample_rate"))

    @staticmethod
    def _reply(status: int, body: dict) -> Forwarded:
        return Forwarded(httpx.Response(status, json=body), None)

    @abc.abstractmethod
    def _answered(self, form: MultipartForm) -> dict[str, Any]:
        """What it says to one call."""


class Transcriber(_Model):
    """Hears "how do" in any audio."""

    def __init__(self, model: str = "parakeet-tdt-0.6b-v2", *, refuse: str = "",
                 speech_end: float = 0.0) -> None:
        super().__init__(ModelRef(model, Mode.GPU), refuse)
        self.speech_end = speech_end

    def _answered(self, form):
        op = form.get("op")
        if not op:  # a whole clip, for the final model
            return {"text": f" by {form.get('model')} ", "language": "en"}
        if op == "feed":
            return {"text": "how do" if self.received else "",
                    "audio_seconds": self._seconds(form), "speech_end": self.speech_end}
        if op == "finish":
            return {"text": "How do I?", "language": "en"}
        return {"session": form.get("session")}


class Listener(_Model):
    """Answers 0.5 for every 32 ms window it completes, needing ``delay_ms`` more audio to finish
    one."""

    def __init__(self, *, delay_ms: float = 0.0, refuse: str = "") -> None:
        super().__init__(ModelRef("silero-vad", Mode.CPU), refuse)
        self.delay_ms, self.windows = delay_ms, 0

    def _answered(self, form):
        if form.get("op") == "open":
            return {"window_ms": 32.0, "delay_ms": self.delay_ms}
        whole = max(0, int((self._seconds(form) - self.delay_ms / 1000) / 0.032 + 1e-9))
        first, new, self.windows = self.windows, whole - self.windows, whole
        return {"first": first, "probabilities": [0.5] * new}
