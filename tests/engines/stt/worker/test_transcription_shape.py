"""The conformance check (D16): the same transcript from faster-whisper (``Segment``/``Word``
attribute objects) and from mlx-whisper (openai-whisper's dicts, through ``MlxRecogniser``)
gives the same reply, key for key and type for type, in every format."""

from __future__ import annotations

import sys
import types

import pytest

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxRecogniser
from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcription import SAMPLE_RATE, SpeechWorker

SECONDS = 4
WORDS = [[(" The", 0.0, 0.4, 0.98), (" capital", 0.4, 1.1, 0.91)], [(" Paris.", 2.0, 2.9, 0.87)]]
SEGMENTS = [
    {"id": 0, "seek": 0, "start": 0.0, "end": 1.1, "text": " The capital",
     "tokens": [50364, 440, 4238], "temperature": 0.0, "avg_logprob": -0.21,
     "compression_ratio": 0.83, "no_speech_prob": 0.012},
    {"id": 1, "seek": 0, "start": 2.0, "end": 2.9, "text": " Paris.",
     "tokens": [50464, 8379, 13], "temperature": 0.0, "avg_logprob": -0.35,
     "compression_ratio": 0.83, "no_speech_prob": 0.012},
]


class _FasterWhisperLike:
    """Answers as faster-whisper does: attribute objects, words ``None`` when not asked."""

    loaded = True
    output = "text"
    accepts_prompt = True
    word_timestamps = True

    def decode(self, audio: bytes) -> list[float]:
        return [0.0] * len(audio)

    def recognise(self, samples, request):
        segments = [types.SimpleNamespace(
            **row, words=[types.SimpleNamespace(word=w, start=s, end=e, probability=p)
                          for w, s, e, p in words] if request.word_timestamps else None)
            for row, words in zip(SEGMENTS, WORDS, strict=True)]
        return Recognition(tuple(segments), types.SimpleNamespace(
            language="en", duration=len(samples) / SAMPLE_RATE))


def _mlx_recogniser(monkeypatch) -> MlxRecogniser:
    def transcribe(audio, **kwargs):
        rows = [dict(row, **({"words": [{"word": w, "start": s, "end": e, "probability": p}
                                        for w, s, e, p in words]}
                             if kwargs["word_timestamps"] else {}))
                for row, words in zip(SEGMENTS, WORDS, strict=True)]
        return {"text": "".join(r["text"] for r in rows), "segments": rows, "language": "en"}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe))
    recogniser = MlxRecogniser("/models/stt/whisper-medium/mlx")
    monkeypatch.setattr(recogniser, "decode", lambda audio: [0.0] * len(audio))
    return recogniser


def _shape(value):
    """Keys and value types, recursively: what a client parses, never the values."""
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shape(item) for item in value]
    return type(value).__name__


@pytest.mark.parametrize("response_format", ["json", "text", "verbose_json"])
@pytest.mark.parametrize("words", [False, True])
def test_both_backends_give_the_same_reply(monkeypatch, response_format, words):
    fields = {"response_format": [response_format]}
    if words:
        fields["timestamp_granularities[]"] = ["word"]
    form = MultipartForm(fields=fields, files={"file": b"\0" * (SECONDS * SAMPLE_RATE)})

    faster = SpeechWorker("whisper-medium", _FasterWhisperLike()).transcribe(form)
    mlx = SpeechWorker("whisper-medium", _mlx_recogniser(monkeypatch)).transcribe(form)

    assert mlx == faster
    assert _shape(mlx[1]) == _shape(faster[1])
    if response_format == "verbose_json":
        assert ("words" in mlx[1]) is words
