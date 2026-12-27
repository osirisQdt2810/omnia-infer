"""``QuotaLedger``: the coordinator's books of every tenant's allowances (D24), leased to the
gateways (``omnia.quota.v1``) and, in process, to the coordinator's own gate.

Per tenant it holds a :class:`TokenBucket` for requests a minute and one for tokens a minute, a
:class:`DailyAllowance` for tokens a UTC day, and the concurrency slots each gateway holds (at
most ``concurrent`` together). A lease first takes in what the gateway spent (tokens beyond what
it was leased are charged as debt; refunded requests given back) and what it gives back, then
grants: in process exactly what was wanted, to a remote gateway at least a twentieth of a
minute's allowance at once. What a remote gateway holds lapses after
:attr:`QuotaLedger.lease_ttl_seconds` without a call (its slots come back, its unspent allowances
are forfeited: an under-admission, never an over-admission); a gateway's new epoch drops what
its last run held, and a gateway known to be gone is forgotten at once. Usage is booked per
tenant per UTC day, the last 31 days kept.

Holds: ``TenantUsage`` (one tenant's day) and ``QuotaLedger``.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import random
import time
from typing import Any, Callable, ClassVar, Mapping, Optional

from omnia_infer.core.home.tenants import TenancySettings, TenantPolicy
from omnia_infer.inference.serving.quota.bucket import DailyAllowance, TokenBucket
from omnia_infer.inference.serving.quota.source import ImmediateQuotaSource
from omnia_infer.inference.serving.quota.terms import (
    Grant,
    LeaseReply,
    LeaseRequest,
    Limit,
    TenantLease,
    TenantTerms,
)

#: The longest ``Retry-After`` a refusal names: a day.
_MAX_RETRY = 86400
_KEEP_DAYS = 31
_DAY_SECONDS = 86400.0


@dataclasses.dataclass
class TenantUsage:
    """What one tenant used in one UTC day."""

    requests: int = 0
    refunded: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_tokens: int = 0
    #: Leases refused, by the limit that bound.
    refused: dict[str, int] = dataclasses.field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.estimated_tokens

    @classmethod
    def of(cls, data: Mapping[str, Any]) -> TenantUsage:
        """A day as :func:`dataclasses.asdict` wrote it; unknown keys ignored."""
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclasses.dataclass
class _Holding:
    """What one gateway's run holds of one tenant."""

    epoch: int
    requests: int = 0
    tokens: int = 0
    slots: int = 0
    expires: float = math.inf
    #: Of :attr:`tokens`, those the daily allowance of UTC day :attr:`day` funded: only those
    #: are ever given back to it (a day's allowance never refunds an earlier day's grant).
    day: str = ""
    day_tokens: int = 0

    def use_tokens(self, count: int, today: str) -> int:
        """``count`` held tokens are spent or returned (older days' first); how many of them
        today's allowance funded."""
        if self.day != today:
            self.day, self.day_tokens = today, 0
        earlier = self.tokens - self.day_tokens
        from_today = max(0, count - earlier)
        self.tokens -= count
        self.day_tokens -= from_today
        return from_today

    def grant_tokens(self, count: int, today: str) -> None:
        if self.day != today:
            self.day, self.day_tokens = today, 0
        self.tokens += count
        self.day_tokens += count


class _Account:
    """One tenant at the ledger: its terms, its buckets and what each gateway holds."""

    def __init__(self, name: str, policy: TenantPolicy, used_today: int,
                 monotonic: Callable[[], float], wall: Callable[[], float]) -> None:
        self.name = name
        self._monotonic = monotonic
        self._wall = wall
        self.policy = policy
        self.terms = TenantTerms.of(name, policy)
        self.requests: Optional[TokenBucket] = None
        self.tokens: Optional[TokenBucket] = None
        self.daily: Optional[DailyAllowance] = None
        self.holdings: dict[str, _Holding] = {}
        self.update(policy, used_today)

    def update(self, policy: TenantPolicy, used_today: int) -> None:
        """New terms: a kept bucket keeps its level (never above the new limit)."""
        self.policy = policy
        self.terms = TenantTerms.of(self.name, policy)
        self.requests = self._bucket(self.requests, policy.requests_per_minute)
        self.tokens = self._bucket(self.tokens, policy.tokens_per_minute)
        if not policy.tokens_per_day:
            self.daily = None
        elif self.daily is None:
            self.daily = DailyAllowance(policy.tokens_per_day, used_today, wall=self._wall)
        else:
            self.daily.per_day = policy.tokens_per_day

    def _bucket(self, bucket: Optional[TokenBucket], per_minute: int) -> Optional[TokenBucket]:
        if not per_minute:
            return None
        if bucket is None:
            return TokenBucket(per_minute, clock=self._monotonic)
        bucket.resize(per_minute)
        return bucket

    def slots_held(self) -> int:
        return sum(h.slots for h in self.holdings.values())


class QuotaLedger(ImmediateQuotaSource):
    """Every tenant's allowances; leases them (``lease_now``), exact in process."""

    #: How long what a remote gateway holds stays valid without a call.
    lease_ttl_seconds: ClassVar[float] = 10.0
    #: A remote lease is at least this share of a minute's (or a day's) allowance.
    remote_chunk_fraction: ClassVar[float] = 0.05

    def __init__(self, settings: TenancySettings, *,
                 books: Optional[Mapping[str, Mapping[str, TenantUsage]]] = None,
                 epoch: Optional[int] = None, monotonic: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        """``books``: what was booked before (``UsageBooks.read()``); ``epoch``: this run's
        (random when None)."""
        self._settings = settings
        self.epoch = epoch or random.SystemRandom().randrange(1, 2 ** 30)
        self._monotonic = monotonic
        self._wall = wall
        self._books: dict[str, dict[str, TenantUsage]] = {
            tenant: {day: dataclasses.replace(usage, refused=dict(usage.refused))
                     for day, usage in days.items()}
            for tenant, days in (books or {}).items()}
        self._accounts: dict[str, _Account] = {}
        #: The UTC day the books count now, and the wall time it ends at.
        self._day_key, self._day_ends = "", -math.inf
        #: The earliest a remote holding lapses (inf: none can).
        self._next_lapse = math.inf
        #: Told the outcome of every lease that wanted something: ``granted``, ``partial`` or
        #: ``refused`` (``QuotaLeaseMetrics``).
        self.on_lease: Optional[Callable[[str], None]] = None

    # --- leasing -----------------------------------------------------------------------------
    def lease_now(self, request: LeaseRequest, *, exact: bool = True) -> LeaseReply:
        """Take in what ``request`` spent and gives back, then grant what it wants: exactly
        (``exact``, in process), or in chunks to a remote gateway, whose holdings then lapse
        after :attr:`lease_ttl_seconds` without another call."""
        now = self._monotonic()
        self._expire(now)
        grants = tuple(self._lease(request, lease, exact, now) for lease in request.tenants)
        return LeaseReply(self.epoch, self.lease_ttl_seconds, grants)

    def terms_now(self, tenant: str) -> TenantTerms:
        return self._account(tenant).terms

    def _lease(self, request: LeaseRequest, lease: TenantLease, exact: bool,
               now: float) -> Grant:
        account = self._account(lease.tenant)
        holding = account.holdings.get(request.gateway_id)
        if holding is None or holding.epoch != request.gateway_epoch:
            holding = account.holdings[request.gateway_id] = _Holding(request.gateway_epoch)
        usage = self._today(lease.tenant)
        today = self._day()
        self._spend(account, holding, lease, usage, today)
        self._give_back(account, holding, lease, today)
        holding.slots = min(lease.slots_held, holding.slots)
        requests, short_r, retry_r = self._grant_requests(account, lease, exact)
        tokens, short_t, retry_t = self._grant_tokens(account, lease, exact)
        slots, short_s = self._grant_slots(account, holding, lease)
        holding.requests += requests
        holding.grant_tokens(tokens, today)
        if not exact:
            holding.expires = now + self.lease_ttl_seconds
            self._next_lapse = min(self._next_lapse, holding.expires)
        short = short_r or short_t or short_s
        retry = max(retry_r, retry_t, 1 if short_s else 0)
        if short:
            usage.refused[short.value] = usage.refused.get(short.value, 0) + 1
        if self.on_lease is not None and (lease.want_requests or lease.want_tokens
                                          or lease.want_slots):
            got = requests or tokens or slots
            self.on_lease("refused" if short and not got else "partial" if short
                          else "granted")
        return Grant(lease.tenant, account.terms, requests, tokens, slots,
                     short or Limit.UNSPECIFIED,
                     min(_MAX_RETRY, max(1, math.ceil(retry))) if short else 0)

    @staticmethod
    def _spend(account: _Account, holding: _Holding, lease: TenantLease,
               usage: TenantUsage, today: str) -> None:
        """What was spent: booked; what it was not leased charged as debt; refunds given
        back."""
        spent = lease.spent
        usage.requests += spent.requests
        usage.refunded += spent.refunded
        usage.prompt_tokens += spent.prompt_tokens
        usage.completion_tokens += spent.completion_tokens
        usage.estimated_tokens += spent.estimated_tokens
        covered = min(holding.requests, spent.requests)
        holding.requests -= covered
        if account.requests is not None:
            account.requests.charge(spent.requests - covered)
            account.requests.give_back(spent.refunded)
        covered = min(holding.tokens, spent.tokens)
        holding.use_tokens(covered, today)
        debt = spent.tokens - covered
        if account.tokens is not None:
            account.tokens.charge(debt)
        if account.daily is not None:
            account.daily.charge(debt)

    @staticmethod
    def _give_back(account: _Account, holding: _Holding, lease: TenantLease,
                   today: str) -> None:
        """What a gateway returns unused: to the minute's buckets; to the daily allowance only
        what today's allowance funded."""
        returned = min(lease.return_requests, holding.requests)
        holding.requests -= returned
        if account.requests is not None:
            account.requests.give_back(returned)
        returned = min(lease.return_tokens, holding.tokens)
        funded_today = holding.use_tokens(returned, today)
        if account.tokens is not None:
            account.tokens.give_back(returned)
        if account.daily is not None:
            account.daily.give_back(funded_today)

    def _chunk(self, want: int, per: int, exact: bool) -> int:
        return want if exact else max(want, math.ceil(per * self.remote_chunk_fraction))

    def _grant_requests(self, account: _Account, lease: TenantLease,
                        exact: bool) -> tuple[int, Optional[Limit], float]:
        bucket = account.requests
        if bucket is None or not lease.want_requests:
            return 0, None, 0.0
        granted = bucket.take(self._chunk(lease.want_requests,
                                          account.policy.requests_per_minute, exact))
        if granted >= lease.want_requests:
            return granted, None, 0.0
        return granted, Limit.REQUESTS_PER_MINUTE, bucket.seconds_until(
            lease.want_requests - granted)

    def _grant_tokens(self, account: _Account, lease: TenantLease,
                      exact: bool) -> tuple[int, Optional[Limit], float]:
        minute, day = account.tokens, account.daily
        if (minute is None and day is None) or not lease.want_tokens:
            return 0, None, 0.0
        per = account.policy.tokens_per_minute or account.policy.tokens_per_day
        target = self._chunk(lease.want_tokens, per, exact)
        left_minute = math.floor(minute.level()) if minute is not None else math.inf
        left_day = day.left if day is not None else math.inf
        granted = int(max(0, min(target, left_minute, left_day)))
        if minute is not None:
            minute.take(granted)
        if day is not None:
            day.take(granted)
        if granted >= lease.want_tokens:
            return granted, None, 0.0
        need = lease.want_tokens - granted
        if day is not None and left_day <= left_minute:
            return granted, Limit.TOKENS_PER_DAY, day.seconds_until_reset()
        return granted, Limit.TOKENS_PER_MINUTE, minute.seconds_until(need)

    @staticmethod
    def _grant_slots(account: _Account, holding: _Holding,
                     lease: TenantLease) -> tuple[int, Optional[Limit]]:
        if not account.policy.concurrent or not lease.want_slots:
            return 0, None
        free = account.policy.concurrent - account.slots_held()
        granted = max(0, min(lease.want_slots, free))
        holding.slots += granted
        return granted, (Limit.CONCURRENT if granted < lease.want_slots else None)

    def _expire(self, now: float) -> None:
        """Holdings past their lease: dropped (slots back, allowances forfeited)."""
        if now < self._next_lapse:
            return
        self._next_lapse = math.inf
        for account in self._accounts.values():
            for gateway in [g for g, h in account.holdings.items() if h.expires <= now]:
                del account.holdings[gateway]
            for holding in account.holdings.values():
                self._next_lapse = min(self._next_lapse, holding.expires)

    def forget(self, gateway_id: str) -> int:
        """A gateway that is gone (a worker that exited, 0.18): whatever it held of every tenant
        is dropped now, as a lapsed lease is (its slots back, its unspent allowances
        forfeited), rather than at its lease's end. How many tenants it held anything of."""
        dropped = 0
        for account in self._accounts.values():
            if account.holdings.pop(gateway_id, None) is not None:
                dropped += 1
        return dropped

    # --- tenants -----------------------------------------------------------------------------
    def _account(self, tenant: str) -> _Account:
        account = self._accounts.get(tenant)
        if account is None:
            account = self._accounts[tenant] = _Account(
                tenant, self._settings.policy(tenant), self._used_today(tenant),
                self._monotonic, self._wall)
        return account

    def _day(self) -> str:
        """The UTC day now, ``YYYY-MM-DD`` (worked out again only once a day ends)."""
        wall = self._wall()
        if not self._day_ends - _DAY_SECONDS <= wall < self._day_ends:
            moment = datetime.datetime.fromtimestamp(wall, datetime.timezone.utc)
            self._day_key = moment.strftime("%Y-%m-%d")
            self._day_ends = wall - wall % _DAY_SECONDS + _DAY_SECONDS
        return self._day_key

    def _today(self, tenant: str) -> TenantUsage:
        return self._books.setdefault(tenant, {}).setdefault(self._day(), TenantUsage())

    def _used_today(self, tenant: str) -> int:
        usage = self._books.get(tenant, {}).get(self._day())
        return usage.tokens if usage is not None else 0

    def update(self, settings: TenancySettings) -> None:
        """New terms, live: every tenant's buckets keep their levels (clamped to the new
        limits); nothing in flight is touched."""
        self._settings = settings
        for name, account in self._accounts.items():
            account.update(settings.policy(name), self._used_today(name))

    def tenants(self) -> list[str]:
        """Every tenant configured, leased or booked."""
        return sorted({*self._settings.tenants, *self._accounts, *self._books})

    @property
    def settings(self) -> TenancySettings:
        """The terms it leases under now."""
        return self._settings

    def policy(self, tenant: str) -> TenantPolicy:
        return self._settings.policy(tenant)

    def view(self, tenant: str) -> dict:
        """``tenant`` now: its terms, what is left of each limit (None: no limit), the slots
        gateways hold, and its usage today."""
        self._expire(self._monotonic())
        account = self._accounts.get(tenant)
        policy = self._settings.policy(tenant)
        minute = account.requests if account is not None else None
        tokens = account.tokens if account is not None else None
        day = account.daily if account is not None else None
        today = self._books.get(tenant, {}).get(self._day(), TenantUsage())
        return {
            "requests_left": (math.floor(minute.level()) if minute is not None
                              else policy.requests_per_minute or None),
            "tokens_left": (math.floor(tokens.level()) if tokens is not None
                            else policy.tokens_per_minute or None),
            "tokens_left_today": (day.left if day is not None else (
                policy.tokens_per_day - today.tokens if policy.tokens_per_day else None)),
            "slots_held": account.slots_held() if account is not None else 0,
            "today": dataclasses.asdict(today),
        }

    def books(self) -> dict[str, dict[str, TenantUsage]]:
        """Every tenant's usage per UTC day, the last 31 days (older days dropped)."""
        today = datetime.datetime.fromtimestamp(self._wall(), datetime.timezone.utc).date()
        oldest = (today - datetime.timedelta(days=_KEEP_DAYS - 1)).strftime("%Y-%m-%d")
        for days in self._books.values():
            for day in [d for d in days if d < oldest]:
                del days[day]
        return {tenant: {day: dataclasses.replace(usage, refused=dict(usage.refused))
                         for day, usage in days.items()}
                for tenant, days in self._books.items() if days}
