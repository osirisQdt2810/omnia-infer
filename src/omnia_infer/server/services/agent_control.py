"""``AgentControl``: the agent protocol's calls as the coordinator's control listener serves them
(``serve --agents per-gpu``): the run's secret checked in constant time, each body read as its
v1 message, the directory asked, and the reply written as proto3 JSON. No FastAPI here: the
listener only carries bytes in and a body out.

Holds: ``AgentDenied`` (a refusal, in the Connect error shape), ``AgentControl``.
"""

from __future__ import annotations

import hmac
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from omnia_infer.inference.agents.protocol import (
    AGENT_WIRE,
    AgentPaths,
    CommandPoll,
    Registration,
    Report,
)
from omnia_infer.inference.agents.wire import WireError

if TYPE_CHECKING:
    from omnia_infer.inference.agents.coordinator import AgentDirectory


class AgentDenied(Exception):
    """A call refused: its HTTP status, and its Connect error ``code`` and message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def body(self) -> dict:
        """The Connect error body: ``{"code": ..., "message": ...}``."""
        return {"code": self.code, "message": self.message}

    @classmethod
    def not_found(cls, path: str) -> AgentDenied:
        return cls(404, "not_found", f"{path} is not a call of this coordinator")

    @classmethod
    def unauthenticated(cls) -> AgentDenied:
        return cls(401, "unauthenticated", "a valid agent secret is required")


class AgentControl:
    """The three calls of ``omnia.agent.v1.AgentControl`` over one ``AgentDirectory``."""

    def __init__(self, directory: "AgentDirectory", secret: str) -> None:
        self._directory = directory
        self._secret = secret.encode()
        #: Each path -> what answers it (a table: a new version is new paths).
        self._calls: dict[str, Callable[[bytes], Awaitable[dict]]] = {
            AgentPaths.REGISTER: self.register, AgentPaths.REPORT: self.report,
            AgentPaths.POLL_COMMANDS: self.commands}

    def knows(self, path: str) -> bool:
        return path in self._calls

    def authorised(self, authorization: str) -> bool:
        """Whether ``authorization`` is ``Bearer <the run's secret>``, compared in constant time."""
        scheme, _, token = authorization.partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(),
                                                                  self._secret)

    async def call(self, path: str, authorization: str, body: bytes) -> dict:
        """Answer one call.

        Raises:
            AgentDenied: an unknown path (404), a wrong secret (401) or a body that is not the
                call's message (400).
        """
        answer = self._calls.get(path)
        if answer is None:
            raise AgentDenied.not_found(path)
        if not self.authorised(authorization):
            raise AgentDenied.unauthenticated()
        return await answer(body)

    async def register(self, body: bytes) -> dict:
        registration = self._read(Registration, body)
        if not registration.agent_id:
            raise AgentDenied(400, "invalid_argument", "agent_id is required")
        return AGENT_WIRE.encode(self._directory.register(registration))

    async def report(self, body: bytes) -> dict:
        return AGENT_WIRE.encode(self._directory.report(self._read(Report, body)))

    async def commands(self, body: bytes) -> dict:
        return AGENT_WIRE.encode(await self._directory.commands(self._read(CommandPoll, body)))

    @staticmethod
    def _read(message: type, body: bytes) -> Any:
        try:
            return AGENT_WIRE.loads(message, body)
        except WireError as exc:
            raise AgentDenied(400, "invalid_argument", str(exc)) from None
