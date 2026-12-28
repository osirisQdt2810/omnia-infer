"""One request to a model on its way: what the pipeline's steps hand on.

    UpstreamCall  what the client sent, as it goes on to the model
    Exchange      the call, and what the steps found out about it so far
    Forwarded     what came back: the reply, its place, and the tap on what a stream uses
    Stage         one step, and the rest of the way it is given (``Onward``)
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Awaitable, Callable, Mapping, Optional, Protocol

if TYPE_CHECKING:
    import httpx

    from omnia_infer.client.schemas.values import ModelRef
    from omnia_infer.core.contracts.admission.flow import Flow
    from omnia_infer.core.contracts.admission.grant import Grant
    from omnia_infer.core.telemetry import RequestContext
    from omnia_infer.gateway.quota.usage import Usage, UsageTap


@dataclasses.dataclass(frozen=True)
class UpstreamCall:
    #: The kind of model that answers it.
    kind: str
    method: str
    path: str
    body: bytes
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: Whether its reply says how many tokens it used (or lets the gateway estimate them); any
    #: other is counted as a request only.
    counts_tokens: bool = False


@dataclasses.dataclass
class Exchange:
    call: UpstreamCall
    #: The request being served: its number, whose it is, its log line. None outside one.
    context: Optional["RequestContext"] = None
    #: The model and mode it runs on (``Resolve``: no step before it may ask).
    ref: "ModelRef" = dataclasses.field(init=False)
    #: Who it is for, as fair admission weighs it (``Quota``, under tenancy only).
    flow: Optional["Flow"] = None
    #: Told, in this order, what its reply used, once it is over (a stream's: when it ends);
    #: None: its tokens are not counted.
    endings: list[Callable[[Optional["Usage"]], None]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Forwarded:
    response: "httpx.Response"
    #: Where it runs: told once a streamed reply has ended.
    grant: "Grant"
    #: A streamed reply's, where somebody asks what it used: fed and closed by the relay.
    usage: Optional["UsageTap"] = None


#: The rest of the way: the steps after this one, down to the model and back.
Onward = Callable[[Exchange], Awaitable[Forwarded]]


class Stage(Protocol):
    """One step of every request to a model. A new one is a class with this method, in a file of
    its own in ``stages/``, and its place in ``Pipeline.of``.

    It awaits only ``onward``, and what it itself waits for; what it raises, the client is told."""

    async def __call__(self, exchange: Exchange, onward: Onward) -> Forwarded:
        """``await onward(exchange)``, with what is to do before the model and after it."""
        ...
