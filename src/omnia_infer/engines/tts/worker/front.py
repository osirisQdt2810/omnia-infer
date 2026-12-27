"""``SpeechFront``: ``POST /v1/audio/speech``, the same for every synthesizer."""

from __future__ import annotations

import json

from omnia_infer.engines.tts.worker.encoder import AudioEncoder
from omnia_infer.engines.tts.worker.synthesizer import Synthesizer
from omnia_infer.engines.worker.server import RequestError

#: The pace range every synthesizer clamps to, rather than refusing (Omnia's own ``tts.speed``).
MIN_SPEED, MAX_SPEED = 0.5, 2.0


class SpeechFront:
    """Routes ``/v1/audio/speech`` to one :class:`Synthesizer`, and ``/v1/audio/voices``."""

    def __init__(self, synthesizer: Synthesizer) -> None:
        self.synthesizer = synthesizer

    def ready(self) -> bool:
        return self.synthesizer.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        path = path.rstrip("/")
        if method == "GET" and path == "/v1/audio/voices":
            payload = {"model": self.synthesizer.model_id,
                       "voices": [{"id": v} for v in self.synthesizer.voices]}
            return 200, json.dumps(payload).encode("utf-8"), "application/json"
        if method != "POST" or path != "/v1/audio/speech":
            raise RequestError(f"no route for {method} {path}")
        if not self.synthesizer.loaded:
            raise RequestError("the model is still loading")
        try:
            request = json.loads(body or b"{}")
        except ValueError as exc:
            raise RequestError("the request body must be JSON") from exc
        if not isinstance(request, dict):
            raise RequestError("the request body must be a JSON object")
        text, voice = request.get("input"), request.get("voice") or ""
        if not isinstance(text, str) or not text.strip():
            raise RequestError("'input' must be non-empty text")
        try:
            speed = min(MAX_SPEED, max(MIN_SPEED, float(request.get("speed", 1.0))))
        except (TypeError, ValueError) as exc:
            raise RequestError("'speed' must be a number") from exc
        response_format = request.get("response_format", "mp3")
        pcm = self.synthesizer.speak(text, voice, speed=speed)
        audio = AudioEncoder(self.synthesizer.sample_rate).encode(pcm, response_format)
        content_type = {"mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/opus",
                        "flac": "audio/flac", "pcm": "audio/pcm"}.get(response_format,
                                                                      "application/octet-stream")
        return 200, audio, content_type
