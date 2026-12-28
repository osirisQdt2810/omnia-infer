"""``Streamer``: one utterance of a live transcription, decoded as it arrives (1.5, D50).

Two kinds, one contract: the generic one runs the recogniser's whole pass over everything heard so
far (any recogniser can; the cost grows with the utterance), and an engine's own carries the
model's state from chunk to chunk.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.base import Recogniser


class Streamer(abc.ABC):
    """One utterance on one loaded recogniser."""

    def __init__(self, recogniser: "Recogniser") -> None:
        self.recogniser = recogniser

    @abc.abstractmethod
    def feed(self, samples: Any) -> str:
        """Take the next ``samples`` (16 kHz mono float32) and say everything heard so far
        (tentative: a later chunk may change it)."""

    @abc.abstractmethod
    def close(self) -> None:
        """Let go of what the utterance holds (a model's cache); nothing more is fed."""
