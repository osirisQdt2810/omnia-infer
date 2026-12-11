"""What a reply used, read from the reply itself: its ``usage`` when the engine reports one,
else an estimate (counted apart, ``estimated``).

Holds: ``Usage`` (one reply's tokens) and ``UsageTap`` (a streamed reply watched chunk by chunk;
its admission ended with what it used once the stream is over, however it ended).
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import TYPE_CHECKING, ClassVar, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.serving.quota.gate import Admission

_EVENT = b"data:"
_USAGE = re.compile(rb'"usage"\s*:\s*(?!null)')


@dataclasses.dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Not reported by the engine: prompt from the request's size, completion from the events.
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @staticmethod
    def of(data: object) -> Optional[Usage]:
        """An OpenAI ``usage`` object as a :class:`Usage`; None when it is not one."""
        if not isinstance(data, dict):
            return None
        prompt, completion = data.get("prompt_tokens"), data.get("completion_tokens", 0)
        if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0
                   for n in (prompt, completion)):
            return None
        return Usage(prompt, completion)


class UsageTap:
    """A streamed reply's usage: :meth:`feed` sees every chunk (counting its SSE events and
    keeping the last :attr:`TAIL_BYTES`), :meth:`close` ends the admission with the last
    event's ``usage``, else an estimate: the events as completion tokens, a quarter of the
    request's bytes as prompt tokens."""

    TAIL_BYTES: ClassVar[int] = 8192

    def __init__(self, admission: "Admission", request_bytes: int) -> None:
        self.admission = admission
        self.request_bytes = request_bytes
        self.events = 0
        self._chunks: list[bytes] = []
        self._held = 0
        self._carry = b""
        self._closed = False

    @staticmethod
    def of_body(body: bytes, request_bytes: int) -> Usage:
        """A whole JSON reply's ``usage``; else an estimate (0 completion tokens)."""
        try:
            data = json.loads(body) if body else None
        except ValueError:
            data = None
        usage = Usage.of(data.get("usage")) if isinstance(data, dict) else None
        return usage if usage is not None else Usage(request_bytes // 4, 0, estimated=True)

    def feed(self, chunk: bytes) -> None:
        """One chunk as relayed: its events counted (one split across chunks included)."""
        joined = self._carry + chunk
        self.events += joined.count(_EVENT)
        self._carry = joined[-(len(_EVENT) - 1):]
        self._chunks.append(chunk)
        self._held += len(chunk)
        if self._held > 2 * self.TAIL_BYTES:
            self._chunks = [self._tail]
            self._held = len(self._chunks[0])

    @property
    def _tail(self) -> bytes:
        """The last :attr:`TAIL_BYTES` bytes seen."""
        return b"".join(self._chunks)[-self.TAIL_BYTES:]

    def usage(self) -> Usage:
        """What the stream used, as far as it went: the last event carrying a ``usage``
        (only those are parsed), else an estimate."""
        tail = self._tail
        for match in reversed(list(_USAGE.finditer(tail))):
            start = tail.rfind(b"\n", 0, match.start()) + 1
            end = tail.find(b"\n", match.end())
            line = tail[start:end if end >= 0 else len(tail)].strip()
            if not line.startswith(_EVENT):
                continue
            try:
                data = json.loads(line[len(_EVENT):])
            except ValueError:
                continue
            usage = Usage.of(data.get("usage")) if isinstance(data, dict) else None
            if usage is not None:
                return usage
        done = 1 if b"[DONE]" in tail else 0
        return Usage(self.request_bytes // 4, max(0, self.events - done), estimated=True)

    def close(self) -> None:
        """The stream is over (completed, its client gone, or its engine gone): the admission
        ends with what it used. Once only."""
        if self._closed:
            return
        self._closed = True
        self.admission.end(self.usage())
