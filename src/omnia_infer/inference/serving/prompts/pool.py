"""``TokenizerPool``: the routing process's tokenizer lanes (D31), the one exception to C1 (§6.13
rule 3): rendering a template is CPU-bound Python, so it runs in processes of its own, never on
the loop and never in a thread.

A lane is one ``spawn`` process (safe on Windows and macOS), started at its first job or
warm-up and alive for the server's life. It dials the routing process back on a loopback port
the pool listens on (with the pool's secret), and jobs and answers travel that one connection
as length-prefixed pickles, answered in order: no thread, no queue but the socket, so a job's
round trip is two socket writes and the lane's own work. A request goes to the lane its first
prompt chunk names, so prompts that share a start (a system prompt, a history) meet the same
PrefixStore. A lane holds at most :attr:`TokenizerPool.lane_depth` jobs; a request waits at
most :attr:`TokenizerPool.timeout_seconds` for its answer (the job runs on and fills the
store); a lane whose process died is started again after a pause that doubles from
:attr:`TokenizerPool.restart_seconds` to :attr:`TokenizerPool.max_restart_seconds`. Nothing
here is imported on a desktop: ``multiprocessing`` loads at the first lane.

Holds: ``TokenizerPool`` (and its ``_Lane``).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import importlib.util
import logging
import os
import pickle
import secrets
import struct
import time
from typing import Any, Callable, ClassVar, Optional

from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.local import TokenizeJob, TokenizeResult, encode

_LOG = logging.getLogger(__name__)
#: How long a lane's process may take to dial back before it is taken as broken.
_START_SECONDS = 120.0


class _LaneLost(Exception):
    """A lane's process or its connection is gone."""


class _Lane:
    """One process, and what the loop knows of it: its connection, the jobs it holds, and
    whether it is broken."""

    def __init__(self, index: int, pool: "TokenizerPool") -> None:
        self.index = index
        self._pool = pool
        self.process: Any = None
        self._link: Optional[_LaneLink] = None
        self.starting: Optional[asyncio.Task] = None
        #: The answers awaited, in the order the jobs were sent.
        self._answers: collections.deque[asyncio.Future] = collections.deque()
        #: ``time.monotonic()`` before which a broken lane is not started again.
        self.broken_until = 0.0
        self._pause = pool.restart_seconds

    @property
    def pending(self) -> int:
        return len(self._answers)

    @property
    def broken(self) -> bool:
        return time.monotonic() < self.broken_until

    @property
    def ready(self) -> bool:
        return self._link is not None

    def start(self) -> "asyncio.Task":
        """Its process begun, in the background, unless it runs or is starting."""
        if self.starting is None or (self.starting.done() and self._link is None):
            self.starting = asyncio.ensure_future(self._start())
            self.starting.add_done_callback(self._started)
        return self.starting

    def _started(self, task: "asyncio.Task") -> None:
        """A start that failed (its process never dialed back) breaks the lane, read once."""
        if not task.cancelled() and task.exception() is not None:
            self.broke(_LaneLost(f"it did not start ({type(task.exception()).__name__})"))

    async def _start(self) -> None:
        import multiprocessing

        from omnia_infer.inference.serving.prompts.local import serve

        port, secret = await self._pool.listening()
        dialed = self._pool.expect(f"{secret}:{self.index}")
        process = multiprocessing.get_context("spawn").Process(
            target=serve, args=(port, f"{secret}:{self.index}", self._pool.entry_name),
            name=f"omnia-infer tokenizer lane {self.index}", daemon=True)
        process.start()
        self.process = process
        try:
            link = await asyncio.wait_for(dialed, _START_SECONDS)
        except BaseException as exc:
            self._end(process)
            self.process = None
            if isinstance(exc, asyncio.TimeoutError):  # never a caller's own wait running out
                raise _LaneLost("it did not dial back") from None
            raise
        link.lane = self
        self._link = link

    def send(self, job: Any) -> "asyncio.Future[Any]":
        """``job`` sent; its answer's future, in this lane's order.

        Raises:
            _LaneLost: its connection is gone.
        """
        if self._link is None or self._link.closing:
            raise _LaneLost("not connected")
        data = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
        self._link.write(struct.pack(">I", len(data)) + data)
        answer: asyncio.Future = asyncio.get_running_loop().create_future()
        self._answers.append(answer)
        return answer

    def answered(self, answer: Any) -> None:
        """The next answer, read off the connection (in the lane's order)."""
        future = self._answers.popleft()
        if not future.done():
            future.set_result(answer)
        self._pause = self._pool.restart_seconds

    def broke(self, error: BaseException) -> None:
        """Its process is gone: every awaited answer fails, and it is not started again for a
        pause that doubles."""
        if self._pool.closed:
            return
        self._drop(error)
        self.broken_until = time.monotonic() + self._pause
        _LOG.warning("tokenizer lane %d stopped (%s); starting it again in %.1f s", self.index,
                     error, self._pause)
        self._pause = min(self._pause * 2, self._pool.max_restart_seconds)

    def _drop(self, error: BaseException) -> None:
        link, self._link = self._link, None
        if link is not None:
            link.close()
        while self._answers:
            future = self._answers.popleft()
            if not future.done():
                future.set_exception(_LaneLost(str(error)))
                future.exception()  # read: a timed-out job's loss is nobody's error
        if self.process is not None:
            self._end(self.process)
            self.process = None

    @staticmethod
    def _end(process: Any) -> None:
        """Stop ``process`` and reap it (a lane's work never needs finishing)."""
        if process.is_alive():
            process.kill()
        process.join(5.0)

    async def close(self) -> None:
        if self.starting is not None and not self.starting.done():
            self.starting.cancel()
            await asyncio.gather(self.starting, return_exceptions=True)
        self._drop(_LaneLost("closed"))


class _LaneLink(asyncio.Protocol):
    """One lane process's connection, read as the loop hands its bytes over: an answer is set
    on its future in the same callback (no reader task, one loop hop fewer per job)."""

    def __init__(self, pool: "TokenizerPool") -> None:
        self._pool = pool
        self.lane: Optional[_Lane] = None
        self._transport: Optional[asyncio.Transport] = None
        self._buffer = bytearray()
        self._said = False

    @property
    def closing(self) -> bool:
        return self._transport is None or self._transport.is_closing()

    def connection_made(self, transport: Any) -> None:
        self._transport = transport
        self._pool.unsaid.add(self)
        sock = transport.get_extra_info("socket")
        if sock is not None:
            import socket

            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def write(self, data: bytes) -> None:
        assert self._transport is not None
        self._transport.write(data)

    def close(self) -> None:
        if self._transport is not None:
            self._transport.close()

    def data_received(self, data: bytes) -> None:
        self._buffer += data
        if not self._said:
            end = self._buffer.find(b"\n")
            if end < 0:
                if len(self._buffer) > 256:
                    self.close()
                return
            said = bytes(self._buffer[:end]).decode("ascii", "replace")
            del self._buffer[:end + 1]
            self._said = True
            self._pool.unsaid.discard(self)
            if not self._pool.dialed(said, self):
                self.close()
                return
        while len(self._buffer) >= 4 and self.lane is not None:
            size = struct.unpack(">I", self._buffer[:4])[0]
            if len(self._buffer) < 4 + size:
                return
            answer = pickle.loads(bytes(self._buffer[4:4 + size]))
            del self._buffer[:4 + size]
            self.lane.answered(answer)

    def connection_lost(self, exc: Optional[BaseException]) -> None:
        self._transport = None
        self._pool.unsaid.discard(self)
        if self.lane is not None and self.lane._link is self:
            why = type(exc).__name__ if exc is not None else "EOF"
            self.lane.broke(_LaneLost(f"its process ended ({why})"))


class TokenizerPool:
    """The lanes, and how a job reaches one."""

    timeout_seconds: ClassVar[float] = 0.1
    lane_depth: ClassVar[int] = 8
    restart_seconds: ClassVar[float] = 1.0
    max_restart_seconds: ClassVar[float] = 30.0

    def __init__(self, lanes: Optional[int] = None, *,
                 entry: Callable[[TokenizeJob], TokenizeResult] = encode) -> None:
        """``lanes``: how many (``max(1, min(4, cpus // 8))`` unless said); ``entry``: what a
        lane runs (a module-level function; the tests' own stand-ins)."""
        count = lanes if lanes is not None else max(1, min(4, (os.cpu_count() or 1) // 8))
        self._lanes = [_Lane(i, self) for i in range(max(1, count))]
        self.entry_name = "" if entry is encode else f"{entry.__module__}:{entry.__qualname__}"
        self.closed = False
        self._secret = secrets.token_hex(16)
        self._server: Optional[asyncio.AbstractServer] = None
        #: The listener's one start, shared by lanes starting together (and closed by aclose).
        self._listen: Optional[asyncio.Task] = None
        self._port = 0
        self._dialing: dict[str, asyncio.Future] = {}
        #: Connections accepted that have not yet said who they are (closed at aclose, which
        #: would otherwise wait for them on Python 3.12.1+).
        self.unsaid: set[_LaneLink] = set()

    @property
    def lanes(self) -> int:
        return len(self._lanes)

    @staticmethod
    def available() -> bool:
        """Whether the ``[kv]`` extra is installed; nothing is imported to tell."""
        return all(importlib.util.find_spec(name) is not None
                   for name in ("tokenizers", "jinja2"))

    def lane(self, lane_key: int) -> _Lane:
        return self._lanes[lane_key % len(self._lanes)]

    # --- the lanes' dial-back listener -----------------------------------------------------------
    async def listening(self) -> tuple[int, str]:
        """The loopback port the lanes dial, and the pool's secret (listening from the first
        lane on; lanes starting together share its one start)."""
        if self._listen is None or (self._listen.done() and self._server is None):
            self._listen = asyncio.ensure_future(self._listening())
        await asyncio.shield(self._listen)
        return self._port, self._secret

    async def _listening(self) -> None:
        loop = asyncio.get_running_loop()
        self._server = await loop.create_server(lambda: _LaneLink(self), "127.0.0.1", 0)
        self._port = self._server.sockets[0].getsockname()[1]

    def expect(self, said: str) -> "asyncio.Future":
        """The connection of the lane that will say ``said``."""
        future = asyncio.get_running_loop().create_future()
        self._dialing[said] = future
        return future

    def dialed(self, said: str, link: _LaneLink) -> bool:
        """A lane's process dialing back: taken when it says what this pool awaits."""
        future = self._dialing.pop(said.strip(), None)
        if future is None or future.done():
            return False
        future.set_result(link)
        return True

    # --- jobs ------------------------------------------------------------------------------------
    def warm(self, files: TokenizerFiles) -> None:
        """Start every lane and load ``files`` there, ahead of the first request (in the
        background; nothing without a running loop: the first job starts it then)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        for lane in self._lanes:
            asyncio.ensure_future(self._warm(lane, files))

    async def _warm(self, lane: _Lane, files: TokenizerFiles) -> None:
        if self.closed or lane.broken:
            return
        with contextlib.suppress(Exception):
            await asyncio.shield(lane.start())
        if lane.ready and not self.closed and lane.pending < self.lane_depth:
            with contextlib.suppress(_LaneLost):
                lane.send(files)

    async def submit(self, job: TokenizeJob, lane_key: int) -> TokenizeResult:
        """``job``'s answer from lane ``lane_key``, within :attr:`timeout_seconds`; else a
        result of ``busy`` (the lane holds :attr:`lane_depth` jobs, or is still starting),
        ``timeout`` or ``broken`` (its process is gone or restarting), and the route stays
        approximate."""
        lane = self.lane(lane_key)
        if self.closed or lane.broken:
            return TokenizeResult("broken", detail="lane restarting")
        deadline = time.monotonic() + self.timeout_seconds  # one budget: a start, the answer
        if not lane.ready:
            try:
                await asyncio.wait_for(asyncio.shield(lane.start()), self.timeout_seconds)
            except asyncio.TimeoutError:
                return TokenizeResult("busy", detail="lane starting")
            except Exception:  # noqa: BLE001 - it did not start: broken (``_started``)
                return TokenizeResult("broken", detail="lane did not start")
        if lane.pending >= self.lane_depth:
            return TokenizeResult("busy", detail="lane full")
        try:
            answer = lane.send(job)
        except _LaneLost as exc:
            lane.broke(exc)
            return TokenizeResult("broken", detail="lane lost")
        try:
            return await asyncio.wait_for(asyncio.shield(answer),
                                          max(0.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            return TokenizeResult("timeout", detail="no answer in time")
        except _LaneLost:
            return TokenizeResult("broken", detail="lane lost")

    def populate(self, job: TokenizeJob, lane_key: int) -> None:
        """Encode and store ``job`` in the background (a partial's follow-up); dropped when
        the lane is busy, broken or not running."""
        lane = self.lane(lane_key)
        if self.closed or lane.broken or not lane.ready or lane.pending >= self.lane_depth:
            return
        try:
            lane.send(job)
        except _LaneLost as exc:
            lane.broke(exc)

    async def aclose(self) -> None:
        """Stop every lane and reap its process; their jobs are dropped."""
        self.closed = True
        for lane in self._lanes:
            await lane.close()
        if self._listen is not None and not self._listen.done():
            self._listen.cancel()
            await asyncio.gather(self._listen, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            for link in list(self.unsaid):
                link.close()
            await self._server.wait_closed()
