"""``VoiceActivityEngine``: where a live recording is speech (1.7, D52)."""

from __future__ import annotations

from typing import ClassVar

from omnia_infer.client.schemas.values import Kind
from omnia_infer.engines.base import WorkerEngine


class VoiceActivityEngine(WorkerEngine):
    """A live recording in, where it is speech out."""

    kind: ClassVar[Kind] = Kind.VAD
