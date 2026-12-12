"""The gateway channel's messages (``omnia.gateway.v1``, D30): what a gateway worker process and
its supervisor say to each other, one :class:`Frame` per Connect envelope on one loopback TCP
stream per worker (``contracts/omnia/gateway/v1/gateway.proto``), written as proto3 JSON by
:data:`GATEWAY_WIRE`.

A worker says ``Hello`` and is answered ``Welcome`` (or the stream closes: refused); then
``Ready`` once it accepts. Per request it asks ``Admit`` (the request's routing digest and its
tenant's flow) and is answered ``Admitted`` (the replica, and a ticket) or ``Refused``; it sends
the request to the engine itself, then says ``Release`` with the outcome, and ``StreamEnded``
once a streamed reply it relays is over. ``Resolve`` and ``Ensure`` ask the supervisor what the
worker's route table cannot answer. The supervisor pulls metrics (``MetricsPull`` /
``MetricsSnapshot``), pings (``Ping`` / ``Pong``) and drains (``Drain`` / ``Bye``).

Holds: ``GATEWAY_PROTOCOL``, ``RefusalReason``, ``Outcome``, ``RouteDigest``, ``FlowTerms``,
``PromptInput``, ``Admit``, ``Admitted``, ``Refused``, ``Release``, ``StreamEnded``, ``Cancel``,
``Resolve``, ``Failure``, ``Resolved``, ``Ensure``, ``Ensured``, ``Hello``, ``Welcome``, ``Ready``,
``MetricsPull``, ``MetricsSnapshot``, ``Drain``, ``Bye``, ``Ping``, ``Pong``, ``Frame``,
``GATEWAY_WIRE``.
"""

from __future__ import annotations

import dataclasses
import enum
import json
from typing import Any, ClassVar, Mapping, Optional

from omnia_infer.core.telemetry.merge import Label, MetricFamily, MetricSample
from omnia_infer.core.wire import ProtoJson, WireError, WireSchema
from omnia_infer.inference.serving.replicas.fairness import Flow
from omnia_infer.inference.serving.routing.request import RouteRequest

#: The channel's protocol version, said in ``Hello``.
GATEWAY_PROTOCOL = 1


class RefusalReason(enum.Enum):
    """Why the supervisor would not admit a request: each the serving layer's "not now"."""

    UNSPECIFIED = 0
    QUEUE_FULL = 1
    DISPLACED = 2
    LOAD_TIMEOUT = 3
    SATURATED = 4
    ENGINE_BUSY = 5
    INSUFFICIENT_MEMORY = 6
    IN_USE_BY_ANOTHER_USER = 7
    NOT_REGISTERED = 8
    UNAVAILABLE = 9


class Outcome(enum.Enum):
    """How an admitted request's send ended, as its ticket is released."""

    UNSPECIFIED = 0
    #: A whole reply was read.
    DONE = 1
    #: A streamed reply began: the ticket's stream ends with ``StreamEnded``.
    STREAMING = 2
    #: Nothing reached the engine (a refused connection, or a node's unsent marker).
    UNSENT = 3
    #: A node's proxy could not be reached.
    UNREACHABLE = 4
    #: The send failed after the engine may have had the request.
    FAILED = 5


@dataclasses.dataclass(frozen=True)
class RouteDigest:
    """What the router reads of a request (D21): its ``RouteRequest``, hashes as 16 hex
    digits."""

    chunks: tuple[str, ...] = ()
    session: str = ""
    blocks: tuple[str, ...] = ()
    block_tokens: int = 0
    prompt_tokens: int = 0

    @classmethod
    def of(cls, request: RouteRequest) -> RouteDigest:
        return cls(tuple(f"{c:016x}" for c in request.chunks), request.session,
                   tuple(f"{b:016x}" for b in request.blocks), request.block_tokens,
                   request.prompt_tokens)

    def request(self) -> RouteRequest:
        """The ``RouteRequest`` it carries, exactly.

        Raises:
            ValueError: a hash that is not hex.
        """
        return RouteRequest(tuple(int(c, 16) for c in self.chunks), self.session,
                            tuple(int(b, 16) for b in self.blocks), self.block_tokens,
                            self.prompt_tokens)


@dataclasses.dataclass(frozen=True)
class FlowTerms:
    """Who a request is for (tenancy, D23): its tenant, weight and priority rank."""

    tenant: str = ""
    weight: float = 0.0
    rank: int = 0

    @classmethod
    def of(cls, flow: Flow) -> FlowTerms:
        return cls(flow.tenant, flow.weight, flow.rank)

    def flow(self) -> Flow:
        return Flow(self.tenant, self.weight, self.rank)


@dataclasses.dataclass(frozen=True)
class PromptInput:
    """A request as the supervisor's tokenizer reads it (0.19, D31): its route and its body."""

    path: str = ""
    #: The body, UTF-8 (at most 1 MiB).
    body: str = ""

    #: The largest body sent, and the largest encoding of one (an envelope holds 4 MiB).
    MAX_BODY_BYTES: ClassVar[int] = 1 << 20
    MAX_ENCODED_BYTES: ClassVar[int] = 3 << 20

    @classmethod
    def of(cls, path: str, body: bytes) -> Optional[PromptInput]:
        """``body`` posted to ``path``, or None when it is not sent: over 1 MiB, not UTF-8, or
        written as JSON over 3 MiB (the route is then approximate)."""
        if len(body) > cls.MAX_BODY_BYTES:
            return None
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if len(body) * 6 > cls.MAX_ENCODED_BYTES and \
                len(json.dumps(text)) > cls.MAX_ENCODED_BYTES:
            return None
        return cls(path, text)


@dataclasses.dataclass(frozen=True)
class Admit:
    """Worker -> supervisor: admit one request for ``model`` in ``mode``."""

    call: int = 0
    model: str = ""
    mode: str = ""
    #: The request's ``X-Request-Id``, for the supervisor's log lines.
    request_id: str = ""
    #: None: the router reads nothing of it (no profile, or no replica listed).
    digest: Optional[RouteDigest] = None
    #: None: no tenancy.
    flow: Optional[FlowTerms] = None
    #: How long the supervisor may keep trying a request whose replica was lost before it was
    #: sent (agent processes only); 0: the pool's own load wait.
    wait_seconds: float = 0.0
    #: The request, for the supervisor to key (its replicas stream KV events, D31); None: the
    #: digest is all the router reads.
    prompt: Optional[PromptInput] = None


@dataclasses.dataclass(frozen=True)
class Admitted:
    """Supervisor -> worker: send the request to this replica; release ``ticket`` once sent."""

    call: int = 0
    ticket: int = 0
    #: The replica run chosen: ``<replica id>/<generation>``.
    key: str = ""
    base_url: str = ""
    #: Reached through its node agent's proxy: ``headers`` go with the request.
    proxied: bool = False
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: The cached prompt tokens a precise route predicted (D25); absent: none.
    predicted_tokens: Optional[int] = None
    #: A send that never reaches the engine may be tried again (agent processes).
    resend_unsent: bool = False
    #: Seconds the request waited at the supervisor (its replica's start, a slot).
    waited_seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class Refused:
    """Supervisor -> worker: not admitted; ``message`` is the serving layer's own words."""

    call: int = 0
    reason: RefusalReason = RefusalReason.UNSPECIFIED
    message: str = ""
    retry_after: int = 0
    #: ``gpu_unavailable``'s reason (``insufficient_memory``, ``in_use_by_another_user``).
    reason_code: str = ""


@dataclasses.dataclass(frozen=True)
class Release:
    """Worker -> supervisor (one-way): the ticket's send is over, with ``outcome``."""

    ticket: int = 0
    outcome: Outcome = Outcome.UNSPECIFIED


@dataclasses.dataclass(frozen=True)
class StreamEnded:
    """Worker -> supervisor (one-way): the ticket's streamed reply has ended."""

    ticket: int = 0


@dataclasses.dataclass(frozen=True)
class Cancel:
    """Worker -> supervisor (one-way): the client of ``call`` is gone; stop admitting it."""

    call: int = 0


@dataclasses.dataclass(frozen=True)
class Resolve:
    """Worker -> supervisor: the model and mode a request runs on, the table not saying."""

    call: int = 0
    kind: str = ""
    model: str = ""
    #: "": the mode header named none.
    mode: str = ""


@dataclasses.dataclass(frozen=True)
class Failure:
    """A refusal the supervisor raised, as the worker answers it: the error body's code,
    message, HTTP status and extra fields (in their order), and its ``Retry-After``. A code of
    "" is a failure no error code names (the worker answers 500)."""

    code: str = ""
    message: str = ""
    status: int = 0
    extra: tuple[Label, ...] = ()
    retry_after: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class Resolved:
    """Supervisor -> worker: ``Resolve``'s answer."""

    call: int = 0
    model: str = ""
    mode: str = ""
    error: Optional[Failure] = None


@dataclasses.dataclass(frozen=True)
class Ensure:
    """Worker -> supervisor: register the pool of ``model`` in ``mode`` (it is not in the
    table)."""

    call: int = 0
    model: str = ""
    mode: str = ""


@dataclasses.dataclass(frozen=True)
class Ensured:
    """Supervisor -> worker: ``Ensure``'s answer."""

    call: int = 0
    error: Optional[Failure] = None


@dataclasses.dataclass(frozen=True)
class Hello:
    """Worker -> supervisor, first: who it is, with the run's secret."""

    worker_id: str = ""
    pid: int = 0
    version: str = ""
    protocol: int = 0
    secret: str = ""


@dataclasses.dataclass(frozen=True)
class Welcome:
    """Supervisor -> worker: taken; where it reads the route table and leases quotas
    (``control_url``), where every request it does not serve goes (``admin_url``), the CA a node's
    proxy is checked against (PEM, "": the system's), and on Windows its copy of the listening
    socket (``socket.share``, base64)."""

    epoch: int = 0
    tenancy: bool = False
    nodes_ca: str = ""
    control_url: str = ""
    admin_url: str = ""
    listen_share: str = ""


@dataclasses.dataclass(frozen=True)
class Ready:
    """Worker -> supervisor: it accepts on the shared socket."""


@dataclasses.dataclass(frozen=True)
class MetricsPull:
    """Supervisor -> worker: its metrics, for a scrape."""

    call: int = 0


@dataclasses.dataclass(frozen=True)
class MetricsSnapshot:
    """Worker -> supervisor: ``MetricsPull``'s answer, every family of its registry."""

    call: int = 0
    families: tuple[MetricFamily, ...] = ()


@dataclasses.dataclass(frozen=True)
class Drain:
    """Supervisor -> worker: stop accepting, finish what is in flight, then say ``Bye``."""


@dataclasses.dataclass(frozen=True)
class Bye:
    """Worker -> supervisor, last: drained, with what was still in flight."""

    in_flight: int = 0


@dataclasses.dataclass(frozen=True)
class Ping:
    """Supervisor -> worker, every second: answered ``Pong`` with the same ``seq``."""

    seq: int = 0


@dataclasses.dataclass(frozen=True)
class Pong:
    seq: int = 0


@dataclasses.dataclass(frozen=True)
class Frame:
    """One message of the stream: exactly one member of ``body`` is set."""

    hello: Optional[Hello] = None
    welcome: Optional[Welcome] = None
    ready: Optional[Ready] = None
    admit: Optional[Admit] = None
    admitted: Optional[Admitted] = None
    refused: Optional[Refused] = None
    release: Optional[Release] = None
    stream_ended: Optional[StreamEnded] = None
    cancel: Optional[Cancel] = None
    resolve: Optional[Resolve] = None
    resolved: Optional[Resolved] = None
    ensure: Optional[Ensure] = None
    ensured: Optional[Ensured] = None
    metrics_pull: Optional[MetricsPull] = None
    metrics: Optional[MetricsSnapshot] = None
    drain: Optional[Drain] = None
    bye: Optional[Bye] = None
    ping: Optional[Ping] = None
    pong: Optional[Pong] = None

    #: Each message class -> its member of ``body``.
    MEMBERS: ClassVar[Mapping[type, str]] = {}

    @classmethod
    def of(cls, message: Any) -> Frame:
        """``message`` as the one member of a frame."""
        return cls(**{cls.MEMBERS[type(message)]: message})

    @property
    def body(self) -> Any:
        """The member set; None for a frame of a kind this reader does not know."""
        return next((getattr(self, name) for name in self.MEMBERS.values()
                     if getattr(self, name) is not None), None)

    def dumps(self) -> bytes:
        """This frame as proto3 JSON (an envelope's payload): ``GATEWAY_WIRE``'s encoding,
        written straight from its one member (a frame is one message, every time)."""
        name = self.MEMBERS.get(type(self.body))
        if name is None:
            return GATEWAY_WIRE.dumps(self)
        return json.dumps({name: GATEWAY_WIRE.encode(getattr(self, name))}, sort_keys=True,
                          allow_nan=False, separators=(",", ":")).encode()

    @classmethod
    def loads(cls, payload: bytes) -> Frame:
        """An envelope's payload as a frame: ``GATEWAY_WIRE``'s reading, of its members alone
        (a member null, or of a kind this reader does not know, is no member).

        Raises:
            ~omnia_infer.core.wire.WireError: it is not one (not JSON, not an object, two
                members set, a member that is not its message).
        """
        try:
            data = json.loads(payload)
        except ValueError as exc:
            raise WireError(f"not JSON: {exc}") from None
        if not isinstance(data, dict):
            raise WireError(f"Frame expects an object, got {type(data).__name__}")
        members = {}
        for kind, name in cls.MEMBERS.items():
            raw = data.get(name)
            if raw is None:
                raw = data.get(_CAMEL[name])
            if raw is not None:
                members[name] = GATEWAY_WIRE.decode(kind, raw)
        if len(members) > 1:
            raise WireError("Frame: more than one member of body is set")
        return cls(**members)


Frame.MEMBERS = {Hello: "hello", Welcome: "welcome", Ready: "ready", Admit: "admit",
                 Admitted: "admitted", Refused: "refused", Release: "release",
                 StreamEnded: "stream_ended", Cancel: "cancel", Resolve: "resolve",
                 Resolved: "resolved", Ensure: "ensure", Ensured: "ensured",
                 MetricsPull: "metrics_pull", MetricsSnapshot: "metrics", Drain: "drain",
                 Bye: "bye", Ping: "ping", Pong: "pong"}

#: Each member's lowerCamelCase name, which a reader takes too.
_CAMEL = {name: name.split("_")[0] + "".join(w.title() for w in name.split("_")[1:])
          for name in Frame.MEMBERS.values()}

#: How ``gateway.v1``'s values are written.
GATEWAY_WIRE = ProtoJson(WireSchema(
    messages={
        "RouteDigest": RouteDigest, "FlowTerms": FlowTerms, "PromptInput": PromptInput,
        "Admit": Admit,
        "Admitted": Admitted, "Refused": Refused, "Release": Release,
        "StreamEnded": StreamEnded, "Cancel": Cancel, "Resolve": Resolve, "Label": Label,
        "Failure": Failure, "Resolved": Resolved, "Ensure": Ensure, "Ensured": Ensured,
        "Hello": Hello, "Welcome": Welcome, "Ready": Ready, "MetricsPull": MetricsPull,
        "MetricSample": MetricSample, "MetricFamily": MetricFamily,
        "MetricsSnapshot": MetricsSnapshot, "Drain": Drain, "Bye": Bye, "Ping": Ping,
        "Pong": Pong, "Frame": Frame,
    },
    enums={RefusalReason: "REFUSAL_REASON_", Outcome: "OUTCOME_"},
    oneofs={Frame: {"body": tuple(Frame.MEMBERS.values())}},
))
