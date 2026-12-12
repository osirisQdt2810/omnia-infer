"""``TokenizerPool``: the routing process's tokenizer lanes (D31), the one exception to C1 (§6.13
rule 3): rendering a template is CPU-bound Python, so it runs in processes of its own, never on
the loop and never in a thread.

A lane is a ``ProcessPoolExecutor`` of one ``spawn`` process (safe on Windows and macOS),
started at its first job or warm-up, alive for the server's life. A request goes to the lane
its first prompt chunk names, so prompts that share a start (a system prompt, a history) meet
the same PrefixStore. A lane holds at most :attr:`TokenizerPool.lane_depth` jobs; a request
waits at most :attr:`TokenizerPool.timeout_seconds` for its answer (the job runs on and fills
the store); a lane whose process died is started again after a pause that doubles from
:attr:`TokenizerPool.restart_seconds` to :attr:`TokenizerPool.max_restart_seconds`. Nothing
here is imported on a desktop: ``concurrent`` and ``multiprocessing`` load at the first lane.

Holds: ``TokenizerPool`` (and its ``_Lane``).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
import os
import time
from typing import Any, Callable, ClassVar, Optional

from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.local import TokenizeJob, TokenizeResult, encode, warm

_LOG = logging.getLogger(__name__)


class _Lane:
    """One process, and what the loop knows of it: jobs pending, and whether it is broken."""

    def __init__(self, index: int, pool: "TokenizerPool") -> None:
        self.index = index
        self._pool = pool
        self._executor: Any = None
        self.pending = 0
        #: ``time.monotonic()`` before which a broken lane is not started again.
        self.broken_until = 0.0
        self._pause = pool.restart_seconds

    def executor(self) -> Any:
        if self._executor is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            self._executor = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"))
        return self._executor

    @property
    def broken(self) -> bool:
        return time.monotonic() < self.broken_until

    def submit(self, entry: Callable[..., Any], argument: Any) -> "asyncio.Future[Any]":
        """``entry(argument)`` in the lane's process, as an asyncio future counted pending
        until it ends (whoever stopped waiting for it)."""
        future = asyncio.wrap_future(self.executor().submit(entry, argument))
        self.pending += 1
        future.add_done_callback(self._ended)
        return future

    def _ended(self, future: "asyncio.Future[Any]") -> None:
        self.pending -= 1
        error = None if future.cancelled() else future.exception()
        if error is None:
            self._pause = self._pool.restart_seconds
        elif self._dead(error):
            self.broke(error)

    @staticmethod
    def _dead(error: BaseException) -> bool:
        from concurrent.futures.process import BrokenProcessPool

        return isinstance(error, BrokenProcessPool)

    def broke(self, error: BaseException) -> None:
        """Its process is gone: dropped, and not started again for a pause that doubles."""
        if self._executor is None:
            return
        executor, self._executor = self._executor, None
        executor.shutdown(wait=False, cancel_futures=True)
        self.broken_until = time.monotonic() + self._pause
        _LOG.warning("tokenizer lane %d stopped (%s); starting it again in %.0f s", self.index,
                     type(error).__name__, self._pause)
        self._pause = min(self._pause * 2, self._pool.max_restart_seconds)

    def warm(self, files: TokenizerFiles) -> None:
        """Start the process and load ``files`` there, answering nothing."""
        with contextlib.suppress(RuntimeError):  # shutting down, or broken: started later
            self.executor().submit(warm, files).add_done_callback(_retrieved)

    def close(self) -> None:
        """Stop its process now (a job still running is dropped) and reap it."""
        if self._executor is None:
            return
        executor, self._executor = self._executor, None
        for process in list(getattr(executor, "_processes", {}).values()):
            process.terminate()
        executor.shutdown(wait=True, cancel_futures=True)


def _retrieved(future: Any) -> None:
    """Reads a fire-and-forget job's outcome, so a failure is never reported as unread."""
    if not future.cancelled():
        future.exception()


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
        self._entry = entry
        self._closed = False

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

    def warm(self, files: TokenizerFiles) -> None:
        """Start every lane and load ``files`` in it, ahead of the first request."""
        if not self._closed:
            for lane in self._lanes:
                lane.warm(files)

    async def submit(self, job: TokenizeJob, lane_key: int) -> TokenizeResult:
        """``job``'s answer from lane ``lane_key``, within :attr:`timeout_seconds`; else a
        result of ``busy`` (the lane holds :attr:`lane_depth` jobs), ``timeout`` or
        ``broken`` (its process is gone or restarting), and the route stays approximate."""
        lane = self.lane(lane_key)
        if self._closed or lane.broken:
            return TokenizeResult("broken", detail="lane restarting")
        if lane.pending >= self.lane_depth:
            return TokenizeResult("busy", detail="lane full")
        try:
            future = lane.submit(self._entry, job)
        except RuntimeError as exc:  # its executor broke since: dropped, started again later
            lane.broke(exc)
            return TokenizeResult("broken", detail=type(exc).__name__)
        try:
            return await asyncio.wait_for(asyncio.shield(future), self.timeout_seconds)
        except asyncio.TimeoutError:
            return TokenizeResult("timeout", detail="no answer in time")
        except Exception as exc:  # noqa: BLE001 - a lane's failure is never the request's
            return TokenizeResult("broken", detail=type(exc).__name__)

    def populate(self, job: TokenizeJob, lane_key: int) -> None:
        """Encode and store ``job`` in the background (a partial's follow-up); dropped when
        the lane is busy or broken."""
        lane = self.lane(lane_key)
        if self._closed or lane.broken or lane.pending >= self.lane_depth:
            return
        try:
            lane.submit(self._entry, job)
        except RuntimeError as exc:
            lane.broke(exc)

    async def aclose(self) -> None:
        """Stop every lane; their jobs are dropped."""
        self._closed = True
        for lane in self._lanes:
            lane.close()
        await asyncio.sleep(0)
