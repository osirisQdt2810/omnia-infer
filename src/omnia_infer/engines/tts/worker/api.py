"""``SpeechApi``: ``POST /v1/audio/speech`` and ``GET /v1/audio/voices``, the same for every
synthesizer."""

from __future__ import annotations

from typing import Mapping

from omnia_infer.engines.tts.worker.base import Synthesizer
from omnia_infer.engines.tts.worker.encoder import AudioEncoder, UnsupportedFormat
from omnia_infer.engines.worker.server import Reply, RequestError, WorkerApi, as_json

#: The pace range every synthesizer clamps to, rather than refusing (Omnia's own ``tts.speed``).
MIN_SPEED, MAX_SPEED = 0.5, 2.0
CONTENT_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/opus",
                 "flac": "audio/flac", "pcm": "audio/pcm"}


class SpeechApi(WorkerApi):
    worker: Synthesizer

    def routes(self):
        return {"POST /v1/audio/speech": self.speech, "GET /v1/audio/voices": self.voices}

    def voices(self, _headers: Mapping[str, str], _body: bytes) -> Reply:
        return as_json({"model": self.worker.model_id,
                        "voices": [{"id": voice} for voice in self.worker.voices]})

    def speech(self, _headers: Mapping[str, str], body: bytes) -> Reply:
        request = self.json_object(body)
        text = request.get("input")
        if not isinstance(text, str) or not text.strip():
            raise RequestError("'input' must be non-empty text")
        try:
            speed = min(MAX_SPEED, max(MIN_SPEED, float(request.get("speed", 1.0))))
        except (TypeError, ValueError) as exc:
            raise RequestError("'speed' must be a number") from exc
        response_format = request.get("response_format", "mp3")
        voice = self.worker.voice_for(request.get("voice") or "")
        encoder = AudioEncoder(self.worker.sample_rate)
        try:
            encoder.check(response_format)
        except UnsupportedFormat as exc:
            raise RequestError(str(exc)) from exc
        pcm = self.worker.speak(text, voice, speed=speed)
        audio = encoder.encode(pcm, response_format)
        return 200, audio, CONTENT_TYPES.get(response_format, "application/octet-stream")
