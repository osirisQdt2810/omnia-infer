"""``python -m omnia_infer.engines.tts.worker --engine piper|kokoro|viet_tts``.

One process entry point for every TTS worker: they share the request shape
(``POST /v1/audio/speech``) and the stdlib :class:`~omnia_infer.engines.worker.server.WorkerServer`
front; only which synthesizer answers (and its own load arguments) differs.

Holds: ``Synthesizer``, ``TtsApp``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Protocol

from omnia_infer.engines.tts.worker.encoder import AudioEncoder
from omnia_infer.engines.worker.server import RequestError as WorkerRequestError
from omnia_infer.engines.worker.server import WorkerArgs, WorkerServer, retitle

#: The pace range every TTS worker clamps to, rather than refusing (Omnia's own ``tts.speed``).
MIN_SPEED, MAX_SPEED = 0.5, 2.0


class Synthesizer(Protocol):
    loaded: bool

    def load(self) -> None: ...
    def speak(self, text: str, voice: str, **kwargs: Any) -> bytes: ...


class TtsApp:
    """Routes ``/v1/audio/speech`` to one :class:`Synthesizer`, and ``/v1/audio/voices``."""

    def __init__(self, synthesizer: Synthesizer, encoder: AudioEncoder, voices: tuple[str, ...],
                model_id: str, extra_speak_kwargs: dict[str, Any] | None = None) -> None:
        self.synthesizer = synthesizer
        self.encoder = encoder
        self.voices = voices
        self.model_id = model_id
        self._extra = extra_speak_kwargs or {}

    def ready(self) -> bool:
        return self.synthesizer.loaded

    def handle(self, method: str, path: str, headers: dict, body: bytes
              ) -> tuple[int, bytes, str]:
        path = path.rstrip("/")
        if method == "GET" and path == "/v1/audio/voices":
            payload = {"model": self.model_id, "voices": [{"id": v} for v in self.voices]}
            return 200, json.dumps(payload).encode("utf-8"), "application/json"
        if method != "POST" or path != "/v1/audio/speech":
            raise WorkerRequestError(f"no route for {method} {path}")
        if not self.synthesizer.loaded:
            raise WorkerRequestError("the model is still loading")
        try:
            request = json.loads(body or b"{}")
        except ValueError as exc:
            raise WorkerRequestError("the request body must be JSON") from exc
        if not isinstance(request, dict):
            raise WorkerRequestError("the request body must be a JSON object")
        text, voice = request.get("input"), request.get("voice") or ""
        if not isinstance(text, str) or not text.strip():
            raise WorkerRequestError("'input' must be non-empty text")
        try:
            speed = min(MAX_SPEED, max(MIN_SPEED, float(request.get("speed", 1.0))))
        except (TypeError, ValueError) as exc:
            raise WorkerRequestError("'speed' must be a number") from exc
        response_format = request.get("response_format", "mp3")
        pcm = self.synthesizer.speak(text, voice, speed=speed, **self._extra)
        audio = self.encoder.encode(pcm, response_format)
        content_type = {"mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/opus",
                        "flac": "audio/flac", "pcm": "audio/pcm"}.get(response_format,
                                                                      "application/octet-stream")
        return 200, audio, content_type


def _build(engine: str, model_dir: str) -> tuple[Synthesizer, int, tuple[str, ...], dict]:
    if engine == "piper":
        from omnia_infer.engines.tts.worker.synthesizers import PiperWorker

        worker = PiperWorker(model_dir)
        return worker, 22050, (), {}
    if engine == "kokoro":
        from omnia_infer.engines.tts.worker.pins import VOICE_FILES
        from omnia_infer.engines.tts.worker.synthesizers import KokoroWorker

        worker = KokoroWorker(model_dir)
        return worker, worker.sample_rate, tuple(sorted(VOICE_FILES)), {"device": "auto"}
    if engine == "viet_tts":
        from omnia_infer.engines.tts.worker.synthesizers import VietTtsWorker

        worker = VietTtsWorker(model_dir)
        return worker, worker.sample_rate, (), {}
    raise SystemExit(f"unknown TTS engine {engine!r}")


def main() -> None:
    parser = WorkerArgs.parser("omnia-infer TTS worker")
    parser.add_argument("--engine", required=True, choices=("piper", "kokoro", "viet_tts"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-id", required=True)
    namespace = parser.parse_args()
    retitle(f"omnia-infer: {namespace.engine}")
    args = WorkerArgs.from_namespace(namespace)
    worker, sample_rate, voices, extra = _build(namespace.engine, namespace.model_dir)

    def load() -> None:
        try:
            worker.load()
            print(f"[{namespace.model_id}] loaded ({namespace.engine})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the model's log
            print(f"[{namespace.model_id}] could not load: {type(exc).__name__}: {exc}",
                 file=sys.stderr, flush=True)
            os._exit(1)

    threading.Thread(target=load, name="load-model", daemon=True).start()
    app = TtsApp(worker, AudioEncoder(sample_rate), voices, namespace.model_id, extra)
    WorkerServer(app, args).serve_forever()
