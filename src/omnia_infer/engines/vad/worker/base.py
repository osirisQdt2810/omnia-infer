"""``VoiceDetector``: what a voice-activity engine implements: load one model, then ``listen`` for
each recording, whose ``DetectorState`` hears it window by window."""

from __future__ import annotations

import abc
from typing import Any, ClassVar

from omnia_infer.engines.worker.base import EngineWorker
from omnia_infer.engines.worker.server import WorkerApp


class DetectorState(abc.ABC):
    """One listen's state over a loaded detector."""

    @abc.abstractmethod
    def probability(self, window: Any) -> float:
        """How likely ``window`` (the detector's ``window_samples`` float32 samples, -1 to 1)
        is speech, 0 to 1, after every window before it."""


class VoiceDetector(EngineWorker):
    """Tells speech from any other sound."""

    title: ClassVar[str] = "omnia-infer: voice activity"
    #: Its name in a reply.
    name: ClassVar[str] = ""
    #: The rate it reads, in Hz, and the samples one probability covers.
    sample_rate: ClassVar[int] = 16000
    window_samples: ClassVar[int] = 512

    @abc.abstractmethod
    def listen(self) -> DetectorState:
        """A fresh state: a new recording, nothing heard yet."""

    @property
    def window_ms(self) -> float:
        """The audio one probability covers, in milliseconds."""
        return 1000.0 * self.window_samples / self.sample_rate

    def front(self) -> WorkerApp:
        from omnia_infer.engines.vad.worker.front import ActivityFront
        from omnia_infer.engines.vad.worker.sessions import ActivitySessions

        return ActivityFront(ActivitySessions(self.model_id, self))

    def describe(self) -> str:
        return self.name
