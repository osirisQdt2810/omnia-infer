"""``LiveSessions``: the recordings a worker follows while they are made, one call per chunk.

    LiveSession   one of them; a kind adds what it keeps of it
    LiveSessions  all that are open: opened by name, found again by each call, closed

A call is a multipart form: the session's name (``session``), what is wanted (``op``: ``open``,
``cancel`` or one of the kind's :attr:`~LiveSessions.steps`) and, with a chunk, the ``file``: 16-bit
little-endian mono PCM at the rate the session was opened with (``sample_rate``). One call of a
session runs at a time, and those of two sessions side by side; only an opening is alone. One that
nobody has called for :attr:`~LiveSessions.idle_seconds` (a gateway gone) is closed by the next
call of any.
"""

from __future__ import annotations

import abc
import dataclasses
import sys
import threading
import time
from typing import Any, Callable, ClassVar, Generic, TypeVar

from omnia_infer.core.multipart_form import MultipartForm
from omnia_infer.engines.worker.server import RequestError

#: The rates a client may send (Hz).
MIN_RATE, MAX_RATE = 8000, 96000


@dataclasses.dataclass
class LiveSession:
    """What :class:`LiveSessions` knows of one."""

    name: str = dataclasses.field(default="", init=False)
    #: When a call last reached it, or left it.
    touched: float = dataclasses.field(default=0.0, init=False)
    closed: bool = dataclasses.field(default=False, init=False)
    #: Held by the call that runs.
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, init=False,
                                             repr=False)


S = TypeVar("S", bound=LiveSession)


class LiveSessions(abc.ABC, Generic[S]):
    #: What one is called in a refusal, and what is said when no more may be open.
    noun: ClassVar[str]
    when_full: ClassVar[str]
    #: The most that are open at once, and how long one is kept that nobody calls (seconds).
    max_open: ClassVar[int]
    idle_seconds: ClassVar[float] = 60.0
    #: What may be wanted of an open one, each a method of that name.
    steps: ClassVar[tuple[str, ...]] = ("feed",)

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._open: dict[str, S] = {}
        self._lock = threading.Lock()

    @abc.abstractmethod
    def begin(self, form: MultipartForm) -> tuple[S, dict[str, Any]]:
        """A new session as ``form`` asks for it, and what the caller is told."""

    @abc.abstractmethod
    def feed(self, session: S, form: MultipartForm) -> dict[str, Any]:
        """The next chunk, and what the caller is told."""

    def release(self, session: S) -> None:  # noqa: B027 - most hold nothing but memory
        """Let go of what ``session`` holds beside memory (a model's cache)."""

    @property
    def open_count(self) -> int:
        return len(self._open)

    def handle(self, form: MultipartForm) -> dict[str, Any]:
        """The reply to one call.

        Raises:
            RequestError: an unknown op or session, a second one of a name, too many, or what the
                kind refuses.
        """
        op, name = form.get("op") or "feed", form.get("session").strip()
        ops = ("open", *self.steps, "cancel")
        if op not in ops:
            raise RequestError(f"op must be one of {', '.join(ops)}, not {op!r}")
        if not name or len(name) > 64:
            raise RequestError(f"a {self.noun} call names its session (1 to 64 characters)")
        with self._lock:
            self._close_idle()
            if op == "open":
                return {"session": name, **self._opened(name, form)}
            session = self._open.get(name)
            if session is None:
                raise self._unknown(name)
            session.touched = self.clock()
        with session.lock:
            if session.closed:  # by another call, while this one waited
                raise self._unknown(name)
            try:
                if op == "cancel":
                    self.close(session)
                    return {"session": name, "closed": True}
                return {"session": name, **getattr(self, op)(session, form)}
            finally:
                session.touched = self.clock()

    def close(self, session: S) -> None:
        """Forget ``session``: a step that ends it calls this, whoever holds its lock."""
        session.closed = True
        self._open.pop(session.name, None)
        try:
            self.release(session)
        except Exception as exc:  # noqa: BLE001 - a session's own cleanup, logged
            print(f"closing the {self.noun} {session.name!r} failed: {exc}", file=sys.stderr,
                  flush=True)

    def _opened(self, name: str, form: MultipartForm) -> dict[str, Any]:
        if name in self._open:
            raise RequestError(f"the {self.noun} {name!r} is already open")
        if len(self._open) >= self.max_open:
            raise RequestError(self.when_full)
        session, told = self.begin(form)
        session.name, session.touched = name, self.clock()
        self._open[name] = session
        return told

    def _unknown(self, name: str) -> RequestError:
        return RequestError(f"no open {self.noun} {name!r} (it ended, or this model restarted)")

    def _close_idle(self) -> None:
        now = self.clock()
        for session in list(self._open.values()):
            if now - session.touched > self.idle_seconds and session.lock.acquire(blocking=False):
                try:  # a call that runs is no silence, however long it takes
                    self.close(session)
                finally:
                    session.lock.release()

    @staticmethod
    def rate(form: MultipartForm, default: int) -> int:
        """The rate the recording comes in (Hz).

        Raises:
            RequestError: no whole number, or out of range.
        """
        try:
            rate = int(form.get("sample_rate") or default)
        except ValueError:
            raise RequestError("sample_rate must be a whole number of Hz") from None
        if not MIN_RATE <= rate <= MAX_RATE:
            raise RequestError(f"sample_rate must be {MIN_RATE} to {MAX_RATE} Hz")
        return rate

    @staticmethod
    def chunk(form: MultipartForm) -> bytes:
        """The chunk that came with a call; none: empty.

        Raises:
            RequestError: half a sample.
        """
        pcm = form.files.get("file", b"")
        if len(pcm) % 2:
            raise RequestError("the audio is 16-bit PCM: an even number of bytes")
        return pcm
