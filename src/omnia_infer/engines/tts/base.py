"""``TextToSpeechEngine``: text in, speech out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine
from omnia_infer.engines.tts.options import TextToSpeechOptions


class TextToSpeechEngine(WorkerEngine):
    """Text in, speech out."""

    kind: ClassVar[Kind] = Kind.TTS
    Options: ClassVar[type] = TextToSpeechOptions
