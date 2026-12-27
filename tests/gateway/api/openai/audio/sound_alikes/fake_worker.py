"""A fake ``InferenceService`` for live voice activity: its worker answers each
``POST /v1/audio/activity`` call by the audio it has received so far."""

from __future__ import annotations

import json
import types

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.multipart_form import MultipartForm


class FakeWorker:
    """An ``InferenceService`` whose worker answers 0.5 for every 32 ms window it completes,
    needing ``delay_ms`` more audio to finish one."""

    def __init__(self, *, delay_ms: float = 0.0, refuse: str = "") -> None:
        self.delay_ms, self.refuse = delay_ms, refuse
        self.calls: list[dict] = []
        self.received = self.windows = 0
        self.resolver = self

    async def resolve(self, kind, call):
        assert kind == "vad"
        return ModelRef("silero-vad", Mode.CPU)

    async def call(self, kind, call):
        form = MultipartForm.parse(call.headers["content-type"], call.body)
        op, pcm = form.get("op"), form.files.get("file", b"")
        self.calls.append({"path": call.path, "op": op, "bytes": len(pcm),
                           "model": form.get("model")})
        if op == self.refuse:
            return self._reply(400, {"error": {"message": f"{op} refused"}})
        if op == "open":
            return self._reply(200, {"window_ms": 32.0, "delay_ms": self.delay_ms})
        self.received += len(pcm)
        seconds = self.received / 2 / int(form.get("sample_rate")) - self.delay_ms / 1000
        whole = max(0, int(seconds / 0.032 + 1e-9))
        first, new, self.windows = self.windows, whole - self.windows, whole
        return self._reply(200, {"first": first, "probabilities": [0.5] * new})

    @staticmethod
    def _reply(status, body):
        return types.SimpleNamespace(response=types.SimpleNamespace(
            status_code=status, content=json.dumps(body).encode()))
