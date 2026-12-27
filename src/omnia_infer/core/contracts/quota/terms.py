"""The quota leases' messages (``omnia.quota.v1``, D24): what a gateway asks the coordinator's
ledger for, and what it is granted, written as proto3 JSON by :data:`QUOTA_WIRE`
(``contracts/omnia/quota/v1/quota.proto``).

A gateway learns a tenant's terms (:class:`TenantTerms`: its weight, priority class, the models
it may use and which dimensions are limited), never the limits themselves: it leases
allowances (requests, tokens, concurrency slots) and admits no request beyond what it holds.

Holds: ``Priority``, ``Limit``, ``TenantTerms``, ``Spent``, ``TenantLease``, ``LeaseRequest``,
``Grant``, ``LeaseReply``, ``QuotaPaths``, ``QUOTA_WIRE``.
"""

from __future__ import annotations

import dataclasses
import enum
import fnmatch
from typing import TYPE_CHECKING, ClassVar, Optional

from omnia_infer.core.contracts.wire import ProtoJson, WireSchema

if TYPE_CHECKING:
    from omnia_infer.core.home.tables.tenants import TenantPolicy


class Priority(str, enum.Enum):
    """A tenant's priority class; unspecified reads as normal."""

    UNSPECIFIED = ""
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

    @property
    def rank(self) -> int:
        """0 for high, 1 for normal (and unspecified), 2 for low: a lower rank goes first."""
        return {"high": 0, "low": 2}.get(self.value, 1)


class Limit(str, enum.Enum):
    """One dimension a tenant may be limited in."""

    UNSPECIFIED = ""
    REQUESTS_PER_MINUTE = "requests_per_minute"
    TOKENS_PER_MINUTE = "tokens_per_minute"
    TOKENS_PER_DAY = "tokens_per_day"
    CONCURRENT = "concurrent"


@dataclasses.dataclass(frozen=True)
class TenantTerms:
    """What a gateway needs to know of a tenant: never the numbers."""

    tenant: str = ""
    #: Its share of a full waiting room; 0 reads as 1.
    weight: float = 0.0
    priority: Priority = Priority.UNSPECIFIED
    #: ``fnmatch`` globs over model ids; () is every model.
    models: tuple[str, ...] = ()
    #: The dimensions a gateway must lease before it admits a request.
    limited: tuple[Limit, ...] = ()

    @classmethod
    def of(cls, tenant: str, policy: "TenantPolicy") -> TenantTerms:
        """``tenant``'s terms under ``policy``: every dimension with a limit above 0."""
        limited = tuple(limit for limit in (Limit.REQUESTS_PER_MINUTE, Limit.TOKENS_PER_MINUTE,
                                            Limit.TOKENS_PER_DAY, Limit.CONCURRENT)
                        if getattr(policy, limit.value))
        return cls(tenant, policy.weight, Priority(policy.priority), tuple(policy.models),
                   limited)

    def allows(self, model_id: str) -> bool:
        """Whether the tenant may use ``model_id``."""
        return not self.models or any(fnmatch.fnmatchcase(model_id, glob)
                                      for glob in self.models)


@dataclasses.dataclass(frozen=True)
class Spent:
    """What a gateway spent of a tenant's allowances since its last call."""

    #: Requests admitted.
    requests: int = 0
    #: Of those, requests serving refused (given back).
    refunded: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Tokens a reply did not report, estimated from its size.
    estimated_tokens: int = 0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.estimated_tokens


@dataclasses.dataclass(frozen=True)
class TenantLease:
    """One tenant's part of a lease call."""

    tenant: str = ""
    want_requests: int = 0
    want_tokens: int = 0
    want_slots: int = 0
    #: The concurrency slots it holds after this call.
    slots_held: int = 0
    spent: Spent = Spent()
    #: Allowances it gives back unused.
    return_requests: int = 0
    return_tokens: int = 0


@dataclasses.dataclass(frozen=True)
class LeaseRequest:
    gateway_id: str = ""
    #: A gateway's run: a new one drops what its last run held.
    gateway_epoch: int = 0
    tenants: tuple[TenantLease, ...] = ()


@dataclasses.dataclass(frozen=True)
class Grant:
    """What the ledger grants for one tenant, beyond what the gateway held."""

    tenant: str = ""
    terms: Optional[TenantTerms] = None
    requests: int = 0
    tokens: int = 0
    slots: int = 0
    #: Set when it granted less than was wanted: the limit that bound.
    short_of: Limit = Limit.UNSPECIFIED
    retry_after_seconds: int = 0


@dataclasses.dataclass(frozen=True)
class LeaseReply:
    #: The ledger's run: a gateway that sees another one drops everything it holds.
    ledger_epoch: int = 0
    #: How long what is held stays valid without another call.
    ttl_seconds: float = 0.0
    grants: tuple[Grant, ...] = ()


class QuotaPaths:
    """Where the ledger is served: ``/<package>.<service>/<method>``."""

    SERVICE: ClassVar[str] = "omnia.quota.v1.Quota"
    LEASE: ClassVar[str] = f"/{SERVICE}/Lease"


#: How ``quota.v1``'s values are written.
QUOTA_WIRE = ProtoJson(WireSchema(
    messages={
        "TenantTerms": TenantTerms, "Spent": Spent, "TenantLease": TenantLease,
        "LeaseRequest": LeaseRequest, "Grant": Grant, "LeaseReply": LeaseReply,
    },
    enums={Priority: "PRIORITY_", Limit: "LIMIT_"},
))
