"""A place for one request in one replica: how it is asked for, and how it is given back. The same
in one process, where the coordinator's pools are asked directly, and in a gateway worker, where
they are asked over the line (D29).

    Ask        the request a place is asked for
    Admission  who gives one
    Grant      the place, held until the request has been sent, a stream until it has ended
    Target     where a request with a place goes
    Outcome    what became of it there
    Forward    a request sent, place and all (the gateway's ``Dispatch``)
"""

from __future__ import annotations

import abc
import dataclasses
import enum
from typing import TYPE_CHECKING, Mapping, Optional, Protocol

if TYPE_CHECKING:
    import httpx

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.contracts.admission.flow import Flow


@dataclasses.dataclass(frozen=True)
class Ask:
    """One request for a place. Its body and headers are read only where its model routes by
    them."""

    ref: "ModelRef"
    path: str = ""
    body: bytes = b""
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Who it is for (tenancy: its fair turn).
    flow: Optional["Flow"] = None
    #: How long it may wait to be sent (seconds); 0: as long as its model allows.
    wait_seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class Target:
    """Where a replica's requests go, and over whose connections."""

    #: The engine itself (loopback), or (``proxied``) its node agent's proxy.
    base_url: str
    client: "httpx.AsyncClient"
    proxied: bool = False
    #: What each request carries besides the client's own: to a proxy, the node's token and the
    #: run's name; ``Connection: close`` where the engine does not keep one.
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)


class Outcome(enum.Enum):
    """What became of a request that had a place, as the place is settled (over the line: as its
    ticket is released)."""

    UNSPECIFIED = 0
    #: A whole reply was read.
    DONE = 1
    #: A streamed reply began: its end is told apart (over the line: ``StreamEnded``).
    STREAMING = 2
    #: Nothing reached the engine (a refused connection, or a node's unsent marker).
    UNSENT = 3
    #: A node's proxy could not be reached.
    UNREACHABLE = 4
    #: The send failed after the engine may have had the request.
    FAILED = 5


class Grant(abc.ABC):
    """A place in one replica. :meth:`settle` it once, whatever became of the request."""

    #: The replica's run: ``<replica id>/<generation>``.
    key: str
    target: Target
    #: Whether a request that never reached the engine may be asked for and sent again.
    resend_unsent: bool

    @abc.abstractmethod
    def settle(self, outcome: Outcome) -> None:
        """The send is over: the place is free again, or (``STREAMING``) held for as long as its
        replica's room holds a stream's."""

    @abc.abstractmethod
    def stream_ended(self) -> None:
        """The streamed reply it was settled with has ended. Again, or with no such reply:
        nothing."""


class Admission(abc.ABC):
    """Who gives a request its place, once a replica has room for it."""

    @abc.abstractmethod
    async def admit(self, ask: Ask) -> Grant:
        """A place for ``ask``: its replica chosen (started first if none runs), and a slot there.

        Raises:
            ~omnia_infer.core.contracts.admission.refusals.NotNow: there is none for it now.
            KeyError: nobody knows its model.
        """

    @abc.abstractmethod
    def wait_seconds(self, ref: "ModelRef") -> float:
        """How long a request for ``ref`` may wait to be sent, a replica's start included."""


class Forward(Protocol):
    async def __call__(self, ref: "ModelRef", method: str, path: str, body: bytes,
                       headers: Mapping[str, str]) -> tuple["httpx.Response", Grant]:
        """The reply, and its place: told once a streamed one has ended."""
        ...
