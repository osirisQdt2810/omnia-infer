"""``TranscriptionApi``: a recogniser's three routes, each a multipart form.

    POST /v1/audio/transcriptions   OpenAI's: a recording, what is said in it
    POST /v1/audio/score            candidate transcripts, how likely each is (1.3, 1.4)
    POST /v1/audio/stream           one call of a live transcription (1.5)
"""

from __future__ import annotations

from typing import Mapping

from omnia_infer.engines.stt.worker.base import Recogniser
from omnia_infer.engines.stt.worker.streaming.sessions import StreamSessions
from omnia_infer.engines.stt.worker.transcription import Transcriber
from omnia_infer.engines.worker.server import Reply, WorkerApi, as_json


class TranscriptionApi(WorkerApi):
    def __init__(self, worker: Recogniser) -> None:
        super().__init__(worker)
        self.transcriber = Transcriber(worker)
        self.sessions = StreamSessions(self.transcriber, worker.settings.streaming)

    def routes(self):
        return {"POST /v1/audio/transcriptions": self.transcribe,
                "POST /v1/audio/score": self.score, "POST /v1/audio/stream": self.stream}

    def transcribe(self, headers: Mapping[str, str], body: bytes) -> Reply:
        reply = self.transcriber.transcribe(self.form(headers, body))
        if isinstance(reply, str):
            return 200, reply.encode("utf-8"), "text/plain; charset=utf-8"
        return as_json(reply)

    def score(self, headers: Mapping[str, str], body: bytes) -> Reply:
        return as_json(self.transcriber.score(self.form(headers, body)))

    def stream(self, headers: Mapping[str, str], body: bytes) -> Reply:
        return as_json(self.sessions.handle(self.form(headers, body)))
