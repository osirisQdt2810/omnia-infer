"""``SpeechToTextEngine``: the kind base every speech-recognition engine shares."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer_client.schemas.common import Kind

from omnia_infer.engines.engine import Engine


class SpeechToTextEngine(Engine):
    kind: ClassVar[Kind] = Kind.STT
    transcription_path: ClassVar[str] = "/v1/audio/transcriptions"
    word_timestamps: ClassVar[bool] = True
