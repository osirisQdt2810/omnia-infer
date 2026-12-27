"""What a live transcription's decoder is: one ``Streamer`` per utterance, fed as it arrives
(1.5, D50).

    Streamer     the ABC: ``feed`` samples (the text heard so far), ``close``; each recogniser
                 picks its own
                 (``Recogniser.streamer``), the generic one or a native one
    CHOICES      what ``--streaming`` may pick (``OMNIA_INFER_STT_STREAMING``)

Two kinds, one contract: the generic :class:`~omnia_infer.engines.stt.worker.streaming.redecode.
RedecodeStreamer` runs the recogniser's own offline pass over everything heard so far (any
recogniser can; the cost grows with the utterance), and a native one carries the model's
state from chunk to chunk (parakeet-mlx's cache-aware decoding,
:class:`~omnia_infer.engines.stt.backends.parakeet_mlx.worker.ParakeetMlxStreamer`).
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omnia_infer.engines.stt.worker.base import Recogniser

#: ``--streaming``'s values: ``auto`` (the recogniser's native streamer where it has one, else
#: the generic one), ``native`` (the same, with a warning where there is none) or ``redecode``
#: (always the generic one).
CHOICES = ("auto", "native", "redecode")


class Streamer(abc.ABC):
    """One utterance decoded as it arrives, on one loaded recogniser."""

    def __init__(self, recogniser: "Recogniser") -> None:
        self.recogniser = recogniser

    @abc.abstractmethod
    def feed(self, samples: Any) -> str:
        """Take the next ``samples`` (16 kHz mono float32) and say everything heard so far
        (tentative: a later chunk may change it)."""

    @abc.abstractmethod
    def close(self) -> None:
        """Let go of what the utterance holds (a model's cache); nothing more is fed."""
