"""``AudioSocket``: one live audio WebSocket served (1.5, 1.7): the start frame, then audio and
events both ways until ``finish``, ``cancel`` or the client going.

Two tasks: one reads the client's frames and keeps the audio; the feeder sends it to the model a
feed at a time and writes every event back, so a slow model never stops the audio being read (it
gets more at once next time). A refusal is one ``error`` event, then the close. What a feed is,
and which events it brings, is the session's (a :class:`~omnia_infer.server.services.speech.
WorkerStream`).

Holds ``AudioSocket``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

from fastapi import WebSocketDisconnect

from omnia_infer.client.codec import Codec, CodecError
from omnia_infer.client.errors import ErrorCode, ErrorDetail
from omnia_infer.core.errors import BadRequest, InferFailure

if TYPE_CHECKING:
    from fastapi import WebSocket

    from omnia_infer.server.services.speech.worker_stream import WorkerStream

_LOG = logging.getLogger(__name__)


class AudioSocket:
    """One socket (see the module docstring).

    Args:
        websocket: The client's, its handshake already checked.
        start_type: The dataclass of its first text frame.
        label: What the stream is, for messages ("a live transcription").
        session: Builds the stream's session from the start and the handshake's headers.
    """

    def __init__(self, websocket: "WebSocket", start_type: type, label: str,
                 session: "Callable[[Any, dict], WorkerStream]") -> None:
        self._socket = websocket
        self._start_type = start_type
        self._label = label
        self._new_session = session
        self._wake = asyncio.Event()
        self._finish = False
        self._gone = False

    async def serve(self) -> None:
        """Serve the socket until it ends."""
        await self._socket.accept()
        session: "Optional[WorkerStream]" = None
        feeder: Optional[asyncio.Task] = None
        try:
            start = self._start(await self._socket.receive_text())
            session = self._new_session(start, dict(self._socket.headers))
            await self._send(await session.open())
            feeder = asyncio.create_task(self._feed(session))
            await self._read(session)
            self._wake.set()
            await feeder
        except WebSocketDisconnect:
            self._gone = True
        except InferFailure as failure:
            await self._refuse(failure)
        finally:
            if feeder is not None and not feeder.done():
                self._gone = True
                feeder.cancel()
                await asyncio.gather(feeder, return_exceptions=True)
            if session is not None:  # safe to call again: a finish already closed it there
                await session.cancel()
            await self._close()

    async def _read(self, session: "WorkerStream") -> None:
        """Keep the client's audio until it says ``finish`` or ``cancel``, or goes."""
        while not (self._finish or self._gone):
            message = await self._socket.receive()
            if message["type"] == "websocket.disconnect":
                self._gone = True
            elif message.get("bytes") is not None:
                session.add_audio(message["bytes"])
            elif message.get("text") is not None:
                kind = self._control(message["text"])
                self._finish = self._finish or kind == "finish"
                self._gone = self._gone or kind == "cancel"
            if not self._gone:
                self._wake.set()

    async def _feed(self, session: "WorkerStream") -> None:
        """The feeder: a feed whenever enough audio waits, the last events after ``finish``."""
        try:
            while not self._gone:
                await self._wake.wait()
                self._wake.clear()
                if self._gone:
                    return
                if self._finish:
                    for event in await session.finish():
                        await self._send(event)
                    return
                if session.due:  # a feed takes all that waits; audio since then woke this again
                    for event in await session.feed():
                        await self._send(event)
        except InferFailure as failure:
            self._gone = True
            await self._refuse(failure)
            await self._close()
        except (WebSocketDisconnect, RuntimeError):
            self._gone = True

    def _start(self, text: str) -> Any:
        """The first frame as a start.

        Raises:
            BadRequest: it is not one.
        """
        try:
            data = json.loads(text)
            start = Codec.decode(self._start_type, data) if isinstance(data, dict) else None
        except (ValueError, CodecError, TypeError):
            start = None
        if start is None or start.type != "start":
            raise BadRequest(f'{self._label} starts with {{"type": "start", ...}}')
        return start

    @staticmethod
    def _control(text: str) -> str:
        """A text frame after the start: ``finish``, ``cancel``, or "" (ignored)."""
        try:
            data = json.loads(text)
        except ValueError:
            return ""
        kind = data.get("type") if isinstance(data, dict) else ""
        return kind if kind in ("finish", "cancel") else ""

    async def _send(self, event: Any) -> None:
        await self._socket.send_text(json.dumps(Codec.encode(event)))

    async def _refuse(self, failure: InferFailure) -> None:
        """One ``error`` event (the error body's ``error``), sent if the client still listens."""
        detail = ErrorDetail(failure.message, failure.code or ErrorCode.ENGINE_ERROR,
                             **failure.extra).to_dict()
        try:
            await self._socket.send_text(json.dumps({"type": "error", "error": detail}))
        except (WebSocketDisconnect, RuntimeError):
            _LOG.debug("%s's client left before its error: %s", self._label, failure.message)

    async def _close(self) -> None:
        # Already closed by this side (RuntimeError), or the client went without a word.
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await self._socket.close()
