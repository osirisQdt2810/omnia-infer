"""Where a gateway leases its allowances, and why it refuses a request.

Holds: ``OverQuota`` and ``ModelNotAllowed`` (the gate's refusals), ``QuotaSource`` (a ledger,
however it is reached) and ``ImmediateQuotaSource`` (one that answers without awaiting: the
coordinator's own ledger, in process, where every lease is exact).
"""

from __future__ import annotations

import abc

from omnia_infer.inference.serving.quota.terms import (
    LeaseReply,
    LeaseRequest,
    Limit,
    TenantTerms,
)


class OverQuota(Exception):
    """A tenant is out of ``limit``'s allowance; ``retry_after`` seconds until it may be
    back."""

    def __init__(self, tenant: str, limit: Limit, retry_after: int) -> None:
        what = limit.value.replace("_", " ") if limit.value else "its allowance"
        super().__init__(f"tenant {tenant!r} is over its {what}; try again in "
                         f"{retry_after}s")
        self.tenant = tenant
        self.limit = limit
        self.retry_after = retry_after


class ModelNotAllowed(Exception):
    """A tenant's terms do not list the model a request names."""

    def __init__(self, tenant: str, model: str) -> None:
        super().__init__(f"tenant {tenant!r} may not use {model!r}")
        self.tenant = tenant
        self.model = model


class QuotaSource(abc.ABC):
    """A ledger, however a gateway reaches it."""

    @abc.abstractmethod
    async def lease(self, request: LeaseRequest) -> LeaseReply:
        """The ledger's answer to ``request``.

        Raises:
            Exception: whatever reaching it raised; the gate then keeps what it holds.
        """


class ImmediateQuotaSource(QuotaSource):
    """A ledger that answers without awaiting (in process): every lease is exact."""

    @abc.abstractmethod
    def lease_now(self, request: LeaseRequest) -> LeaseReply:
        """The ledger's answer to ``request``, now."""

    @abc.abstractmethod
    def terms_now(self, tenant: str) -> TenantTerms:
        """``tenant``'s terms as they are now (a lease's ``Grant.terms``, without a lease)."""

    async def lease(self, request: LeaseRequest) -> LeaseReply:
        return self.lease_now(request)
