"""``TenantService``: ``/admin/tenants`` (``cluster.admin``, not in the client): who shares the
server, on what terms, what each has left now and what each used per UTC day; a tenant's own
terms changed or dropped live (written to ``[tenants]``, then the ledger updated). With tenancy
off every call answers ``not_configured``. ``InFlight``: what it asks the gateway's quota gate."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol

from omnia_infer.core.errors import BadRequest, ConfigError, NotConfigured, NotFound

if TYPE_CHECKING:
    from omnia_infer.coordinator.quota.ledger import QuotaLedger
    from omnia_infer.core.home.tables.tenants import TenantStore
    from omnia_infer.core.home.tokens import TokenStore


class InFlight(Protocol):
    """The gateway's quota gate, as far as a tenant's page asks it."""

    def in_flight(self) -> Mapping[str, int]:
        """Each tenant's requests being served now."""


class TenantService:
    def __init__(self, store: "TenantStore", tokens: "TokenStore",
                 ledger: Optional["QuotaLedger"], gate: Optional[InFlight]) -> None:
        """``ledger`` and ``gate``: tenancy's (None: tenancy is off)."""
        self.store = store
        self.tokens = tokens
        self.ledger = ledger
        self.gate = gate

    def _on(self) -> "QuotaLedger":
        if self.ledger is None:
            raise NotConfigured("tenancy is off: add a [tenants] table to config.toml and "
                                "restart")
        return self.ledger

    def _members(self) -> dict[str, list[str]]:
        """Each tenant's tokens, by name."""
        members: dict[str, list[str]] = {}
        for row in self.tokens.names():
            members.setdefault(row.get("tenant") or row["name"], []).append(row["name"])
        return members

    def list(self) -> list[dict]:
        """Every tenant: configured, holding tokens, or seen by the ledger."""
        ledger = self._on()
        names = sorted({*ledger.tenants(), *self._members()})
        return [self.get(name) for name in names]

    def get(self, name: str) -> dict:
        """One tenant: its terms, its tokens, what it has left now, its usage per UTC day.

        Raises:
            NotFound: no such tenant (none configured, none of its tokens, never seen).
        """
        ledger = self._on()
        members = self._members()
        if name not in members and name not in ledger.tenants():
            raise NotFound(f"no tenant called {name!r}")
        view = ledger.view(name)
        in_flight = self.gate.in_flight().get(name, 0) if self.gate is not None else 0
        return {
            "name": name,
            "configured": name in ledger.settings.tenants,
            "tokens": sorted(members.get(name, [])),
            "policy": {**dataclasses.asdict(ledger.policy(name)),
                       "models": list(ledger.policy(name).models)},
            "now": {"in_flight": in_flight, "requests_left": view["requests_left"],
                    "tokens_left": view["tokens_left"],
                    "tokens_left_today": view["tokens_left_today"],
                    "slots_held": view["slots_held"]},
            "usage": {day: dataclasses.asdict(usage)
                      for day, usage in sorted(ledger.books().get(name, {}).items())},
        }

    def put(self, name: str, fields: Any) -> dict:
        """Make ``fields`` tenant ``name``'s own terms (its table replaced), live.

        Raises:
            BadRequest: ``fields`` is not a table of known keys with usable values, or
                ``name`` is not a tenant's name; nothing is written.
        """
        ledger = self._on()
        if not isinstance(fields, dict):
            raise BadRequest("a tenant's terms are an object of weight, priority, "
                             "requests_per_minute, tokens_per_minute, tokens_per_day, "
                             "concurrent and models")
        try:
            settings = self.store.put(name, fields)
        except ConfigError as exc:
            raise BadRequest(str(exc)) from None
        ledger.update(settings)
        return self.get(name)

    def delete(self, name: str) -> dict:
        """Drop tenant ``name``'s own terms (it has the defaults again), live.

        Raises:
            NotFound: it has no table of its own.
        """
        ledger = self._on()
        try:
            settings = self.store.remove(name)
        except ConfigError as exc:
            raise BadRequest(str(exc)) from None
        if settings is None:
            raise NotFound(f"tenant {name!r} has no table of its own in [tenants]")
        ledger.update(settings)
        return {"name": name, "deleted": True}
