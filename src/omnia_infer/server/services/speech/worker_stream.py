"""``WorkerStream``: one live audio stream's calls to a model's worker (1.5, 1.7).

What a :class:`~omnia_infer.server.services.speech.streams.transcript.TranscriptStreamSession` and
a :class:`~omnia_infer.server.services.speech.streams.activity.ActivityStreamSession` share: each
follows one recording on the worker of one model, by ``POST`` calls to one route that name the
stream's session, forwarded through the :class:`~omnia_infer.server.services.inference.
InferenceService` (loaded on demand, admitted, counted and placed like any request).

Holds ``StreamFailure``, ``WorkerStream``.
"""

from __future__ import annotations

import abc
import contextlib
import json
import uuid
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

from omnia_infer.client.errors import STATUS_OF, ErrorCode
from omnia_infer.client.schemas.values import MODE_HEADER
from omnia_infer.core.errors import BadRequest, InferFailure
from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.server.services.inference import UpstreamCall

if TYPE_CHECKING:
    from omnia_infer.server.services.inference import InferenceService

#: The rates a start may name (Hz).
MIN_RATE, MAX_RATE = 8000, 96000


class StreamFailure(InferFailure):
    """A worker's refusal of a stream call, with the code its error body named."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.code = code if code in STATUS_OF else ErrorCode.ENGINE_ERROR


class WorkerStream(abc.ABC):
    """One recording followed by one model (see the module docstring).

    Args:
        inference: Forwards each call to the model's worker.
        model: The model the start names ("": the kind's first installed one).
        sample_rate: The audio's rate, in Hz (16-bit mono PCM).
        headers: The socket's handshake headers (the mode header is read from them).
        session_id: The session's name on the worker (a fresh one by default).
    """

    #: The model kind that serves it, and its worker's route.
    kind: ClassVar[str] = ""
    path: ClassVar[str] = ""
    #: Audio a feed waits for before it is sent (seconds); more goes at once when the worker is
    #: behind.
    feed_seconds: ClassVar[float] = 0.0

    def __init__(self, inference: "InferenceService", model: str, sample_rate: int,
                 headers: Mapping[str, str] = (), *, session_id: str = "") -> None:
        self.inference = inference
        self.model = model
        self.sample_rate = sample_rate
        self.session_id = session_id or uuid.uuid4().hex
        wanted = MODE_HEADER.lower()
        self._mode = next((v for k, v in dict(headers).items() if k.lower() == wanted), "")
        self._pending = bytearray()
        self._open = False

    # --- what the socket asks ----------------------------------------------------------------
    @abc.abstractmethod
    async def open(self) -> Any:
        """Check the start and open the session on the worker (the model loads first); the
        ``ready`` event."""

    @abc.abstractmethod
    async def feed(self) -> list:
        """Send what waits; the events it brings."""

    async def finish(self) -> list:
        """No more audio comes: the last events (none unless the stream has a final word)."""
        return await self.feed()

    def add_audio(self, pcm: bytes) -> None:
        """Keep a chunk until the next feed (16-bit mono PCM at the start's rate)."""
        self._pending += pcm

    @property
    def due(self) -> bool:
        """Whether enough audio waits for a feed."""
        return len(self._pending) >= self.feed_seconds * self.sample_rate * 2

    async def cancel(self) -> None:
        """Close the session on the worker; safe to call again."""
        if not self._open:
            return
        self._open = False
        with contextlib.suppress(InferFailure):  # the worker ends an idle session itself
            await self._call("cancel", b"")

    # --- the calls ---------------------------------------------------------------------------
    def _check_rate(self) -> None:
        """Raises:
            BadRequest: the start's rate is out of range."""
        if not MIN_RATE <= self.sample_rate <= MAX_RATE:
            raise BadRequest(f"sample_rate must be {MIN_RATE} to {MAX_RATE} Hz",
                             param="sample_rate")

    def _take_pending(self) -> bytes:
        """Every whole sample that waits, taken."""
        pcm = bytes(self._pending[: len(self._pending) // 2 * 2])
        del self._pending[: len(pcm)]
        return pcm

    def _fields(self) -> dict[str, list[str]]:
        """What a call says besides its session, op and rate."""
        return {}

    def _check(self, ref: Any) -> None:
        """Take the resolved model; a subclass refuses one it cannot use."""
        self.model = ref.id

    async def _call(self, op: str, pcm: bytes, *, resolve: bool = False) -> dict[str, Any]:
        """One call to the model's worker; its JSON reply.

        Raises:
            StreamFailure: the worker refused it (its code and message).
            InferFailure: the inference service's refusals.
        """
        fields = {"model": [self.model], "session": [self.session_id], "op": [op],
                  "sample_rate": [str(self.sample_rate)], **self._fields()}
        call = self._upstream(self.path, fields, pcm)
        if resolve:
            self._check(await self.inference.resolver.resolve(self.kind, call))
        return self._json((await self.inference.call(self.kind, call)).response)

    def _upstream(self, path: str, fields: dict[str, list[str]], file: bytes) -> UpstreamCall:
        content_type, body = MultipartForm(fields, {"file": file} if file else {}).encode(
            f"omnia-stream-{uuid.uuid4().hex}")
        headers = {"content-type": content_type}
        if self._mode:
            headers[MODE_HEADER] = self._mode
        return UpstreamCall("POST", path, body, headers)

    @staticmethod
    def _json(response: Any) -> dict[str, Any]:
        """A worker's reply as JSON.

        Raises:
            StreamFailure: an error status: the body's code, else ``bad_request`` for a 400 (a
                worker refuses bad input with its message only) or ``engine_error``.
        """
        try:
            data = json.loads(response.content or b"{}")
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if response.status_code >= 400:
            raw = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = raw.get("code") or raw.get("type") or (
                ErrorCode.BAD_REQUEST if response.status_code == 400 else ErrorCode.ENGINE_ERROR)
            raise StreamFailure(str(code), str(raw.get("message") or
                                               f"the model answered HTTP {response.status_code}"))
        return data
