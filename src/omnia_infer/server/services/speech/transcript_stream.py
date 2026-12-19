"""``TranscriptStreamSession``: one live transcription on the gateway (1.5, D50), between the
client's WebSocket (``server/api``) and the speech model's worker.

The client's :class:`~omnia_infer.client.schemas.openai.transcription.StreamStart` names a model
with the ``stream`` capability (its catalog entry's), and a language it streams; the session
then forwards the audio to the model's worker as ``POST /v1/audio/stream`` calls through the
:class:`~omnia_infer.server.services.inference.InferenceService` (loaded on demand, admitted and
counted like any request): one ``open`` (which waits for the model to load: the client hears
``ready`` once it listens), one ``feed`` per :data:`FEED_SECONDS` of audio, or more at once when
the worker is behind (a call carries everything that arrived meanwhile), and one ``finish``.

Each feed's hypothesis becomes a ``partial`` when its text changed; once words have been heard
and the last one ended ``endpoint_ms`` before the audio's end, one ``endpoint`` follows. The
final pass is the worker's (the model's full context over the whole utterance), or, when the
start names a ``final_model``, that model's transcription of the whole utterance (a WAV the
session writes from the audio it kept).

Holds ``StreamFailure``, ``TranscriptStreamSession``.
"""

from __future__ import annotations

import contextlib
import io
import json
import uuid
import wave
from typing import TYPE_CHECKING, Any, Mapping

from omnia_infer.client.errors import STATUS_OF, ErrorCode
from omnia_infer.client.schemas.openai.transcription import (
    StreamEvent,
    StreamEventType,
    StreamStart,
)
from omnia_infer.client.schemas.values import MODE_HEADER
from omnia_infer.core.errors import BadRequest, InferFailure
from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.server.services.failures import LanguageUnsupported
from omnia_infer.server.services.inference import UpstreamCall

if TYPE_CHECKING:
    from omnia_infer.inference.catalog import ModelCatalog
    from omnia_infer.server.services.inference import InferenceService

#: The worker's route for a live transcription's calls.
STREAM_PATH = "/v1/audio/stream"
#: Audio a feed waits for before it is sent (seconds): the partials' cadence (D50's bench).
FEED_SECONDS = 0.32
#: The pause after words that sends ``endpoint`` when the start names none (milliseconds).
ENDPOINT_MS = 1200
#: The most audio one stream takes (seconds): the worker's own limit.
MAX_SECONDS = 120.0
#: The rates a start may name (Hz).
MIN_RATE, MAX_RATE = 8000, 96000


class StreamFailure(InferFailure):
    """A worker's refusal of a stream call, with the code its error body named."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message, **extra)
        self.code = code if code in STATUS_OF else ErrorCode.ENGINE_ERROR


class TranscriptStreamSession:
    """One live transcription (see the module docstring).

    Args:
        inference: Forwards each call to the model's worker.
        start: The client's first frame.
        headers: The socket's handshake headers (the mode header is read from them).
        catalog: Where the model's ``stream`` capability and languages are read (the pinned
            catalog by default).
        session_id: The session's name on the worker (a fresh one by default).
    """

    def __init__(self, inference: "InferenceService", start: StreamStart,
                 headers: Mapping[str, str] = (), *, catalog: "ModelCatalog | None" = None,
                 session_id: str = "") -> None:
        from omnia_infer.inference.catalog import ModelCatalog

        self.inference = inference
        self.catalog = catalog or ModelCatalog()
        self.start = start
        self.session_id = session_id or uuid.uuid4().hex
        wanted = MODE_HEADER.lower()
        self._mode = next((v for k, v in dict(headers).items() if k.lower() == wanted), "")
        self.model = start.model
        self._endpoint = (start.endpoint_ms or ENDPOINT_MS) / 1000.0
        self._pending = bytearray()
        self._kept = bytearray()
        self._text = ""
        self._heard_seconds = 0.0
        self._ended = False
        self._open = False

    # --- what the socket asks ----------------------------------------------------------------
    async def open(self) -> StreamEvent:
        """Check the start, open the session on the worker (the model loads first), and say
        ``ready`` with the languages it streams.

        Raises:
            BadRequest: a rate out of range, or a model without the ``stream`` capability.
            LanguageUnsupported: a language the model does not stream.
            StreamFailure: the worker's refusal.
            InferFailure: the model cannot be resolved or loaded (the inference service's).
        """
        start = self.start
        if not MIN_RATE <= start.sample_rate <= MAX_RATE:
            raise BadRequest(f"sample_rate must be {MIN_RATE} to {MAX_RATE} Hz",
                             param="sample_rate")
        reply = await self._call("open", b"", resolve=True)
        self._open = True
        del reply
        return StreamEvent(StreamEventType.READY, model=self.model, languages=self._languages,
                           final_model=start.final_model or self.model)

    def add_audio(self, pcm: bytes) -> None:
        """Keep a chunk until the next feed (16-bit mono PCM at the start's rate).

        Raises:
            BadRequest: the stream is past :data:`MAX_SECONDS`.
        """
        if len(self._kept) + len(pcm) > MAX_SECONDS * self.start.sample_rate * 2:
            raise BadRequest(f"a live transcription takes at most {MAX_SECONDS:.0f} s of audio")
        self._pending += pcm
        self._kept += pcm

    @property
    def due(self) -> bool:
        """Whether enough audio waits for a feed."""
        return len(self._pending) >= FEED_SECONDS * self.start.sample_rate * 2

    async def feed(self) -> list[StreamEvent]:
        """Send what waits; the ``partial`` (when the text changed) and ``endpoint`` (once)
        it brings."""
        if not self._pending:
            return []
        pcm = bytes(self._pending[: len(self._pending) // 2 * 2])
        del self._pending[: len(pcm)]
        reply = await self._call("feed", pcm)
        seconds = float(reply.get("audio_seconds", 0.0) or 0.0)
        events = []
        text = str(reply.get("text", "") or "")
        if text != self._text:
            self._text = text
            events.append(StreamEvent(StreamEventType.PARTIAL, text=text, model=self.model,
                                      audio_seconds=seconds))
        speech_end = float(reply.get("speech_end", 0.0) or 0.0)
        if text and not self._ended and seconds - speech_end >= self._endpoint:
            self._ended = True
            events.append(StreamEvent(StreamEventType.ENDPOINT, model=self.model,
                                      audio_seconds=seconds))
        return events

    async def finish(self) -> list[StreamEvent]:
        """The last feed's events, then the ``final``: the worker's full-context pass, or the
        start's ``final_model``'s transcription of the whole utterance."""
        events = await self.feed()
        seconds = len(self._kept) / 2 / self.start.sample_rate
        final_model = self.start.final_model
        if final_model and final_model != self.model:
            await self.cancel()
            text, language = await self._transcribe_with(final_model)
        else:
            reply = await self._call("finish", b"")
            self._open = False
            text = str(reply.get("text", "") or "")
            language = str(reply.get("language", "") or "")
            final_model = self.model
        events.append(StreamEvent(StreamEventType.FINAL, text=text, model=self.model,
                                  language=language, audio_seconds=round(seconds, 3),
                                  final_model=final_model))
        return events

    async def cancel(self) -> None:
        """Close the session on the worker (nothing is decoded); safe to call again."""
        if not self._open:
            return
        self._open = False
        with contextlib.suppress(InferFailure):  # the worker ends an idle session itself
            await self._call("cancel", b"")

    # --- the calls ---------------------------------------------------------------------------
    @property
    def _languages(self) -> tuple[str, ...]:
        try:
            return tuple(self.catalog.get(self.model).stream_languages)
        except KeyError:
            return ()

    async def _call(self, op: str, pcm: bytes, *, resolve: bool = False) -> dict[str, Any]:
        """One ``POST /v1/audio/stream`` call to the model's worker; its JSON reply.

        Raises:
            StreamFailure: the worker refused it (its code and message).
            InferFailure: the inference service's refusals.
        """
        fields = {"model": [self.model], "session": [self.session_id], "op": [op],
                  "sample_rate": [str(self.start.sample_rate)],
                  "language": [self.start.language]}
        content_type, body = MultipartForm(fields, {"file": pcm} if pcm else {}).encode(
            f"omnia-stream-{uuid.uuid4().hex}")
        headers = {"content-type": content_type}
        if self._mode:
            headers[MODE_HEADER] = self._mode
        call = UpstreamCall("POST", STREAM_PATH, body, headers)
        if resolve:
            self._check(await self.inference.resolver.resolve("stt", call))
        return self._json((await self.inference.call("stt", call)).response)

    def _check(self, ref: Any) -> None:
        """The resolved model streams, and the start's language is one it streams.

        Raises:
            BadRequest: it has no ``stream`` capability (or no catalog entry).
            LanguageUnsupported: a language it does not stream.
        """
        self.model = ref.id
        try:
            spec = self.catalog.get(ref.id)
        except KeyError:
            spec = None
        if spec is None or "stream" not in spec.capabilities:
            raise BadRequest(f"the model {ref.id!r} cannot transcribe live: pick one with the "
                             "'stream' capability", param="model")
        language = self.start.language.strip().lower()
        if language and spec.stream_languages and language not in spec.stream_languages:
            raise LanguageUnsupported(
                f"the model {ref.id!r} cannot transcribe {language!r} live; it streams "
                f"{', '.join(spec.stream_languages)}", languages=list(spec.stream_languages))

    async def _transcribe_with(self, model: str) -> tuple[str, str]:
        """The whole utterance transcribed by ``model`` (the final pass a start may name)."""
        out = io.BytesIO()
        with wave.open(out, "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(self.start.sample_rate)
            clip.writeframes(bytes(self._kept))
        fields = {"model": [model], "response_format": ["json"]}
        if self.start.language:
            fields["language"] = [self.start.language]
        content_type, body = MultipartForm(fields, {"file": out.getvalue()}).encode(
            f"omnia-final-{uuid.uuid4().hex}")
        headers = {"content-type": content_type}
        if self._mode:
            headers[MODE_HEADER] = self._mode
        response = (await self.inference.call("stt", UpstreamCall(
            "POST", "/v1/audio/transcriptions", body, headers))).response
        data = self._json(response)
        return str(data.get("text", "") or "").strip(), str(data.get("language", "") or "")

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
