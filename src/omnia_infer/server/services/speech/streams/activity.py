"""``ActivityStreamSession``: where one live recording is speech, on the gateway (1.7, D52),
between the client's WebSocket (``server/api``) and the voice-activity model's worker.

A :class:`~omnia_infer.server.services.speech.worker_stream.WorkerStream` over ``POST
/v1/audio/activity``: one ``open`` (which waits for the model to load: the client hears ``ready``
once it listens), then a ``feed`` as soon as the audio that waits completes a window, with
everything that arrived while the last call was out, so a slow worker answers late but never
falls further behind. Every feed that completed a window is one ``activity`` event. Nothing is
kept: a recording may last :data:`MAX_SECONDS`, but only :data:`MAX_WAITING_SECONDS` of it may
wait.

Holds ``ActivityStreamSession``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Mapping

from omnia_infer.client.schemas.openai.transcription import (
    ActivityEvent,
    ActivityEventType,
    ActivityStart,
)
from omnia_infer.core.errors import BadRequest
from omnia_infer.server.services.speech.worker_stream import WorkerStream

if TYPE_CHECKING:
    from omnia_infer.server.services.inference import InferenceService

#: The longest recording one stream follows (seconds).
MAX_SECONDS = 600.0
#: The most audio that may wait for the worker (seconds): beyond it the model is not keeping up.
MAX_WAITING_SECONDS = 30.0


class ActivityStreamSession(WorkerStream):
    """One recording whose speech is followed (see the module docstring)."""

    kind: ClassVar[str] = "vad"
    path: ClassVar[str] = "/v1/audio/activity"

    def __init__(self, inference: "InferenceService", start: ActivityStart,
                 headers: Mapping[str, str] = (), *, session_id: str = "") -> None:
        super().__init__(inference, start.model, start.sample_rate, headers,
                         session_id=session_id)
        self._received = 0
        #: Seconds a window covers, and the audio after it the worker needs to finish it.
        self._window = self._delay = 0.0
        #: Windows judged so far.
        self._judged = 0

    async def open(self) -> ActivityEvent:
        """Open the listen on the worker and say ``ready``, with the audio a window covers.

        Raises:
            BadRequest: a rate out of range.
            StreamFailure: the worker's refusal.
            InferFailure: the model cannot be resolved or loaded (the inference service's).
        """
        self._check_rate()
        reply = await self._call("open", b"", resolve=True)
        self._open = True
        window_ms = float(reply.get("window_ms", 0.0) or 0.0)
        self._window = window_ms / 1000.0
        self._delay = float(reply.get("delay_ms", 0.0) or 0.0) / 1000.0
        return ActivityEvent(ActivityEventType.READY, model=self.model, window_ms=window_ms)

    @property
    def due(self) -> bool:
        """Whether what waits completes the next window."""
        if not self._pending:
            return False
        needed = (self._judged + 1) * self._window + self._delay
        return self._received >= needed * self.sample_rate * 2

    def add_audio(self, pcm: bytes) -> None:
        """Keep a chunk until the next feed.

        Raises:
            BadRequest: the recording is past :data:`MAX_SECONDS`, or more than
                :data:`MAX_WAITING_SECONDS` waits.
        """
        second = self.sample_rate * 2
        if self._received + len(pcm) > MAX_SECONDS * second:
            raise BadRequest(f"a voice-activity stream takes at most {MAX_SECONDS:.0f} s of audio")
        if len(self._pending) + len(pcm) > MAX_WAITING_SECONDS * second:
            raise BadRequest(f"over {MAX_WAITING_SECONDS:.0f} s of audio waits: it is sent faster "
                             "than the model listens")
        self._received += len(pcm)
        super().add_audio(pcm)

    async def feed(self) -> list[ActivityEvent]:
        """Send what waits; the ``activity`` it brings (none until a window is whole)."""
        pcm = self._take_pending()
        if not pcm:
            return []
        reply = await self._call("feed", pcm)
        probabilities = tuple(float(p) for p in reply.get("probabilities") or ())
        if not probabilities:
            return []
        first = int(reply.get("first", 0) or 0)
        self._judged = first + len(probabilities)
        return [ActivityEvent(ActivityEventType.ACTIVITY, model=self.model, first=first,
                              probabilities=probabilities)]
