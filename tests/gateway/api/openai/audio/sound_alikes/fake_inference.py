"""A fake ``InferenceService`` for live transcriptions: it resolves the start's model and
answers each ``POST /v1/audio/stream`` call (and a final model's transcription) by script."""

from __future__ import annotations

import json
import types

from omnia_infer.client.schemas.values import Mode, ModelRef
from omnia_infer.core.multipart_form import MultipartForm


class FakeInference:
    """Records every call; a feed answers the bytes received so far as its text."""

    def __init__(self, model: str = "parakeet-tdt-0.6b-v2", *, refuse: str = "",
                 speech_end: float = 0.0, final: str = "How do I?") -> None:
        self.model = model
        self.refuse = refuse
        self.speech_end = speech_end
        self.final = final
        self.calls: list[dict] = []
        self.received = 0
        self.resolver = self

    async def resolve(self, kind, call):
        return ModelRef(self.model, Mode.GPU)

    async def call(self, kind, call):
        headers = {k.lower(): v for k, v in call.headers.items()}
        form = MultipartForm.parse(headers["content-type"], call.body)
        op = form.get("op")
        self.calls.append({"path": call.path, "op": op, "form": form, "headers": headers})
        if call.path == "/v1/audio/transcriptions":
            return self._reply(200, {"text": f" by {form.get('model')} ", "language": "en"})
        if op == self.refuse:
            return self._reply(400, {"error": {"message": f"{op} refused"}})
        if op == "feed":
            self.received += len(form.files.get("file", b""))
            seconds = self.received / 2 / int(form.get("sample_rate"))
            return self._reply(200, {"text": "how do" if self.received else "",
                                     "audio_seconds": seconds,
                                     "speech_end": self.speech_end})
        if op == "finish":
            return self._reply(200, {"text": self.final, "language": "en"})
        return self._reply(200, {"session": form.get("session")})

    @staticmethod
    def _reply(status, body):
        response = types.SimpleNamespace(status_code=status, content=json.dumps(body).encode())
        return types.SimpleNamespace(response=response)
