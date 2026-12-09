"""``FaultProxy``: a TCP proxy on loopback between an agent and its coordinator, to cut the
control channel (``blackhole``: nothing passes, nothing closes), slow it (``delay``) or let it
pass, while the data path is left alone (§5.6's partitions)."""

from __future__ import annotations

import asyncio
import contextlib


class FaultProxy:
    PASS, BLACKHOLE, DELAY = "pass", "blackhole", "delay"

    def __init__(self, upstream_port: int) -> None:
        self.upstream_port = upstream_port
        self.mode = self.PASS
        self.delay_seconds = 0.0
        self.port = 0
        self._server = None
        self._links: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._connection, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        self.cut()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    def blackhole(self) -> None:
        self.mode = self.BLACKHOLE

    def slow(self, seconds: float) -> None:
        self.mode, self.delay_seconds = self.DELAY, seconds

    def heal(self) -> None:
        """Let everything pass again; what was stuck in the hole is dropped with its link."""
        self.mode = self.PASS
        self.cut()

    def cut(self) -> None:
        for writer in list(self._links):
            writer.close()
        self._links.clear()

    async def _connection(self, reader, writer) -> None:
        try:
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.upstream_port)
        except OSError:
            writer.close()
            return
        self._links |= {writer, up_writer}
        await asyncio.gather(self._pipe(reader, up_writer), self._pipe(up_reader, writer),
                             return_exceptions=True)
        for end in (writer, up_writer):
            self._links.discard(end)
            end.close()

    async def _pipe(self, reader, writer) -> None:
        """Forward what ``reader`` gets: each chunk ``delay_seconds`` after it arrived (a link's
        latency: delays do not add up), nothing while the hole is open."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        async def forward() -> None:
            while (item := await queue.get()) is not None:
                arrived, chunk = item
                while self.mode == self.BLACKHOLE:
                    await asyncio.sleep(0.02)
                if self.mode == self.DELAY:
                    await asyncio.sleep(max(0.0, arrived + self.delay_seconds - loop.time()))
                writer.write(chunk)
                await writer.drain()

        sending = asyncio.ensure_future(forward())
        with contextlib.suppress(ConnectionError, OSError):
            while chunk := await reader.read(65536):
                queue.put_nowait((loop.time(), chunk))
        queue.put_nowait(None)
        with contextlib.suppress(ConnectionError, OSError):
            await sending
        writer.close()
