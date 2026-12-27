"""Recognisers for the tests: an engine's own, as its process would make it, and one that needs no
engine."""

from __future__ import annotations

from pathlib import Path

from omnia_infer.engines.stt.worker.audio import SAMPLE_RATE
from omnia_infer.engines.stt.worker.base import Recogniser, Recognition
from omnia_infer.engines.stt.worker.transcript_rows import (
    RecognisedInfo,
    RecognisedSegment,
    RecognisedWord,
)
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.worker.run import read_settings
from omnia_infer.engines.worker.server import RequestError


def made(cls: type[Recogniser], folder: "str | Path" = "/w", model_id: str = "m",
         **told) -> Recogniser:
    """``cls`` over the weights in ``folder``, with what it is ``told``."""
    return cls(model_id, Path(folder), read_settings(cls, told, Path(folder)))


def segment(text: str, seconds: float = 1.0, **known) -> RecognisedSegment:
    """One segment; what a model does not say is empty."""
    return RecognisedSegment(**{
        "id": 0, "seek": 0, "start": 0.0, "end": seconds, "text": text, "tokens": (),
        "temperature": 0.0, "avg_logprob": None, "compression_ratio": 0.0, "no_speech_prob": 0.0,
        **known})


class FakeRecogniser(Recogniser):
    """Decodes ``audio`` to ``len(audio)`` samples, hears "Hello." and records each request."""

    loaded = True
    accepts_prompt = True

    def __init__(self, model_id: str = "whisper-small", **told) -> None:
        super().__init__(model_id, Path("/w"), self.Settings(**told))
        self.requests: list[RecognitionRequest] = []

    def load(self) -> None: ...

    def decode(self, audio: bytes) -> list[float]:
        if audio == b"junk":
            raise RequestError("the file is not audio this server can decode: junk")
        return [0.0] * len(audio)

    def recognise(self, samples, request) -> Recognition:
        self.requests.append(request)
        return Recognition((segment(" Hello.", tokens=(1, 2), avg_logprob=-0.1,
                                    words=(RecognisedWord(" Hello.", 0.0, 1.0, 0.9),)),),
                           RecognisedInfo("en", len(samples) / SAMPLE_RATE))
