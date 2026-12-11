# Conformance vectors: omnia.quota.v1

What any gateway or ledger speaking the quota leases must do with these bytes
(`../../../omnia/quota/v1/quota.proto`, docs/architecture.md D24). Each file is plain JSON (or
JSON lines), so an implementation in any language can replay them.

| Folder | Holds | An implementation must |
|---|---|---|
| `messages/` | one canonical encoding per message (golden files) | decode it to the same values, and write those values back byte-equal after sorting keys |
| `tolerant/` | `input` a reader must accept, and the canonical form it reads as (`expected`) | read `input` and write `expected` |
| `invalid/` | `input` a reader must refuse, and why (`reason`) | refuse it |
| `scenarios/` | a ledger's settings, then lease calls and the replies the ledger gives | as a ledger, give every reply exactly |

**Scenarios.** The first line holds `settings`, the ledger's `epoch` and `wall` (UTC seconds at
the start) and a `comment`. `settings` is `{"defaults": {...}, "tenants": {"<name>": {...}}}`,
each object of `weight`, `priority`, `requests_per_minute`, `tokens_per_minute`,
`tokens_per_day`, `concurrent` and `models` as `[tenants]` writes them (absent: the defaults,
`weight` 1, `priority` `normal`, a limit of 0 being no limit); a tenant's keys are laid over
`defaults` key by key, and a tenant with no entry has the defaults. Each next line is either
`{"at", "update"}` (the settings replaced live, every bucket keeping its level, clamped) or a
call: `at` (seconds since the start, on the monotonic clock; the wall clock moves with it),
`exact` (an in-process lease: exactly what is wanted; else a remote one), `lease` (the
`LeaseRequest`) and `expect` (the `LeaseReply`, as written on the wire).

The ledger's rules, which the scenarios pin:

- Per tenant, a bucket a minute for requests and one for tokens (full at start, holding a
  minute's worth, refilled continuously), and an allowance a UTC day for tokens.
- A call first takes in what the gateway `spent` (its requests and tokens beyond what that
  gateway holds are charged at once, a debt the bucket may go below zero for; `refunded` gives
  requests back), then what it returns (never more than it holds), then sets its slots to
  `slots_held` (never more than it was granted).
- It then grants, per dimension the tenant is limited in, `min(available, want)` for an exact
  lease and `min(available, max(want, ceil(limit / 20)))` for a remote one (tokens: of the
  minute's limit, else the day's); slots while all gateways together hold fewer than
  `concurrent`. An unlimited dimension grants nothing and refuses nothing.
- A grant short of what was wanted names the limit that bound (`short_of`: requests, then
  tokens, then slots) and `retry_after_seconds` (ceiling, at least 1, at most 86400): the
  seconds until the bucket holds what is still wanted, until 00:00 UTC for the daily
  allowance, 1 for concurrency.
- What a remote gateway holds lapses `ttl_seconds` after its last call naming the tenant: its
  slots come back, its allowances are forfeited (never given back). A new `gateway_epoch` drops
  what the gateway's last run held. Every reply carries the ledger's own `ledger_epoch`; a
  gateway that sees another one drops everything it holds.

**A gateway in another process** (the swap test, `tests/contracts/test_quota_swap.py`) is
started as `<prefix> --url U --id G`: the prefix is `OMNIA_INFER_QUOTA_GATEWAY_COMMAND` (a JSON
argv list; hidden, test only), `python -m tests.fakes.quota_gateway` by default, and the run's
secret is in `OMNIA_INFER_QUOTA_SECRET`. It leases from `POST U/omnia.quota.v1.Quota/Lease` with
the secret as a bearer token, and flushes (reports what it spent, gives back slots and idle
allowances) every second. Its stdin and stdout carry JSON lines:

- `{"op": "admit", "tenant", "model"}`: answer `{"id"}` when admitted, else
  `{"refused": <limit>, "retry_after": <seconds>}` (`limit` as the `Limit`'s value,
  `requests_per_minute` and so on, or "" when the ledger cannot be reached);
- `{"op": "end", "id", "usage": {"prompt_tokens", "completion_tokens"}}`: answer `{"ended"}`;
- `{"op": "flush"}`: flush now, answer `{"flushed": true}`;
- `{"op": "stop"}`: exit 0.

It exits 2 on a 401 or a 404, and must ignore fields it does not know: the swap test's ledger
adds some to every reply.

Python's runs: `tests/contracts/test_quota_*.py`. The golden files are regenerated with
`OMNIA_INFER_UPDATE_GOLDEN=1`; their diff is a change of the wire.
