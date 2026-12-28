"""One measured request: when it was sent, when its first token and each later one arrived,
and how it ended.

Holds: ``RequestTiming`` (the measurement) and ``TimedRequest`` (sends one streamed chat request
and reads its server-sent events as they arrive).

The first token is the first event whose delta carries text (``content``, or a reasoning
model's ``reasoning_content``/``reasoning``); a role-only first event is not one. The engine's
``usage.completion_tokens`` is the token count when it reports one; otherwise the events with
text are counted. Its ``prompt_tokens`` and cached ones (``prompt_tokens_details``) are kept
when it says them, for the run's cache hit rate.
"""

from __future__ import annotations

import dataclasses
import json
import socket
import time
from typing import TYPE_CHECKING, Callable, Optional

from omnia_infer.core.telemetry.request_context import REQUEST_ID_HEADER

if TYPE_CHECKING:
    from omnia_infer.bootstrap.commands.tools.bench.load.endpoint import ChatEndpoint

#: The id the gateway echoes, as a reply's (lower-cased) headers name it.
_ECHOED = REQUEST_ID_HEADER.lower()
#: The delta fields that carry a token's text.
_TEXT_KEYS = ("content", "reasoning_content", "reasoning")
#: The most lines read after ``[DONE]`` to reach the end of the reply (its blank line and the
#: chunked terminator), so the kept-alive connection can carry the next request.
_DRAIN_LINES = 8


@dataclasses.dataclass(frozen=True)
class RequestTiming:
    """Clock readings in seconds; ``first_token`` None when no token arrived."""

    request_id: str
    server_request_id: str
    ok: bool
    status: int
    error: str
    started: float
    first_token: Optional[float]
    ended: float
    output_tokens: int
    #: Seconds between consecutive events with text: the inter-token latencies.
    gaps: tuple[float, ...]
    #: The prompt's tokens, and of those the ones the engine found cached
    #: (``usage.prompt_tokens_details.cached_tokens``); None when its usage does not say.
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None

    @property
    def ttft(self) -> Optional[float]:
        """Time to the first token."""
        return None if self.first_token is None else self.first_token - self.started

    @property
    def tpot(self) -> Optional[float]:
        """Time per output token after the first; None for fewer than two."""
        if self.first_token is None or self.output_tokens < 2:
            return None
        return (self.ended - self.first_token) / (self.output_tokens - 1)

    @property
    def e2e(self) -> float:
        return self.ended - self.started

    def to_json(self) -> dict:
        """Its ``request`` line: durations in milliseconds, to three decimals."""

        def ms(seconds: Optional[float]) -> Optional[float]:
            return None if seconds is None else round(seconds * 1000, 3)

        return {"request_id": self.request_id, "server_request_id": self.server_request_id,
                "ok": self.ok, "status": self.status, "error": self.error,
                "output_tokens": self.output_tokens, "ttft_ms": ms(self.ttft),
                "tpot_ms": ms(self.tpot), "e2e_ms": ms(self.e2e)}


class TimedRequest:
    """Sends one request through an endpoint and times its stream."""

    def __init__(self, endpoint: "ChatEndpoint",
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self._endpoint = endpoint
        self._clock = clock

    async def run(self, request_id: str, body: bytes) -> RequestTiming:
        """Send ``body`` as ``request_id``; never raises for what the network or the server
        does: that is a failed timing, with its error code."""
        started = self._clock()
        try:
            reply = await self._endpoint.open(body, {REQUEST_ID_HEADER: request_id})
        except OSError as exc:
            return RequestTiming(request_id, "", False, 0, self._code_of(exc), started, None,
                                 self._clock(), 0, ())
        try:
            if reply.status >= 400:
                try:
                    said = b"".join([line async for line in reply.lines])
                except OSError:
                    said = b""
                return RequestTiming(request_id, reply.headers.get(_ECHOED, ""), False,
                                     reply.status, self._error_in(said, reply.status), started,
                                     None, self._clock(), 0, ())
            return await self._stream(request_id, reply, started)
        finally:
            reply.close()

    async def _stream(self, request_id: str, reply, started: float) -> RequestTiming:
        first = last = None
        gaps: list[float] = []
        events, usage, error, done = 0, None, "", False
        prompt = cached = None
        try:
            async for raw in reply.lines:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    error = self._error_in(data, 200)
                    break
                if isinstance(event.get("usage"), dict) \
                        and event["usage"].get("completion_tokens") is not None:
                    usage = int(event["usage"]["completion_tokens"])
                    prompt, cached = self._prompt_figures(event["usage"])
                if self._has_text(event):
                    now = self._clock()
                    if first is None:
                        first = now
                    else:
                        gaps.append(now - last)
                    last = now
                    events += 1
        except OSError as exc:
            error = self._code_of(exc)
        ended = self._clock()
        if done:
            await self._drain(reply)
        if not error and not done:
            error = "incomplete_stream"
        tokens = usage if usage is not None else events
        return RequestTiming(request_id, reply.headers.get(_ECHOED, ""), not error,
                             reply.status, error, started, first, ended, tokens, tuple(gaps),
                             prompt, cached)

    @staticmethod
    def _prompt_figures(usage: dict) -> tuple[Optional[int], Optional[int]]:
        """A usage's prompt tokens and cached ones, each None when it does not say."""

        def count(value) -> Optional[int]:
            return value if isinstance(value, int) and not isinstance(value, bool) \
                and value >= 0 else None

        details = usage.get("prompt_tokens_details")
        cached = count(details.get("cached_tokens")) if isinstance(details, dict) else None
        return count(usage.get("prompt_tokens")), cached

    @staticmethod
    async def _drain(reply) -> None:
        """Read what follows ``[DONE]`` (outside the measurement), at most a few lines: a server
        writing on after it is cut off when the reply is closed."""
        read = 0
        try:
            async for _line in reply.lines:
                read += 1
                if read >= _DRAIN_LINES:
                    break
        except OSError:
            pass

    @staticmethod
    def _has_text(event: dict) -> bool:
        for choice in event.get("choices") or ():
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if isinstance(delta, dict) and any(delta.get(key) for key in _TEXT_KEYS):
                return True
        return False

    @staticmethod
    def _error_in(said: bytes, status: int) -> str:
        """The error code a body names (the gateway's ``error.code``); ``http_<status>``."""
        try:
            error = json.loads(said).get("error")
        except (ValueError, AttributeError):
            error = None
        code = (error.get("code") or error.get("type")) if isinstance(error, dict) else None
        return str(code) if code else f"http_{status}"

    @staticmethod
    def _code_of(exc: BaseException) -> str:
        if isinstance(exc, ConnectionRefusedError):
            return "connection_refused"
        if isinstance(exc, (socket.timeout, TimeoutError)):
            return "timeout"
        return "connection_error"
