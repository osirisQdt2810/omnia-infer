"""``TextToSpeechEngine``: text in, speech out."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class TextToSpeechEngine(WorkerEngine):
    kind: ClassVar[Kind] = Kind.TTS
