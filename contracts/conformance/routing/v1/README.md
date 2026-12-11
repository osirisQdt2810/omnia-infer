# Conformance vectors: omnia.routing.v1

What any reader of the route table must do with these bytes
(`../../../omnia/routing/v1/routing.proto`, docs/architecture.md D16, D20 and D21). Each file is
plain JSON (or JSON lines), so a reader in any language can replay them.

| Folder | Holds | A reader must |
|---|---|---|
| `messages/` | one canonical encoding per message (golden files; `AdmissionLimits.fair_queuing.json`, 0.16, the same message with fair queuing on) | decode it to the same values, and write those values back byte-equal after sorting keys |
| `tolerant/` | `input` a reader must accept, and the canonical form it reads as (`expected`) | read `input` and write `expected` |
| `invalid/` | `input` a reader must refuse, and why (`reason`) | refuse it |
| `requests/` | a request (`body_text`, or `body_base64`; `headers`) and what it reads as (`chunks`, `session`) | reproduce `chunks` and `session` exactly |
| `decisions/` | a table row, then steps: the gateway's counts and a request, and the choice | reproduce every choice and its reason |

**Requests.** `pad_to_bytes`, when given, pads the body with trailing spaces to that many bytes
(the 1 MiB cap, without a 1 MiB file). `chunks` are 16 hex digits each, `session` 16 hex digits
or "". What a request reads as is D21's canonical prompt text: the tools as Python's
`json.dumps(tools, sort_keys=True)` (ASCII only, separators `", "` and `": "`, Python's float
repr), then each message's role, `\u001f`, its content (a string, or each part's `text`, any
other part dumped the same way) and `\u001e`; else `prompt` (a string, or its strings joined by
`\u001e`); else `input`. Its leading full chunks of 512 characters (at most 64) are hashed, each
chained to the one before: `h_i = blake2b-64(h_(i-1) as 8 big-endian bytes + chunk_i)`, the text
encoded as WTF-8 (UTF-8 that lets a lone surrogate through). The session is the `X-Session-Id`
header (any case, stripped), else the body's `user`, as a blake2b-64 digest. A body over 1 MiB,
or without a `{` in its first 256 bytes after leading whitespace, has no prompt.

**Decisions.** The first line holds `routes` (a `ModelRoutes`, as written on the wire) and a
`comment`. Each next line is either `routes` (the row replaced, the affinity memory kept) or a
step: `counts` (each counted replica's `key`, `load`, `waiting`, `queue_full`), `request`
(`chunks`, `session`) and `expect`: `{"key", "reason"}`; `{"refused": "saturated"}` (the profile
enforces saturation); or `{"none": true}` (the row drains, or no READY replica is counted). A row
with no profile records no reason (`""`). Weighted totals are IEEE-754 doubles summed in the
profile's order; ties go to the first replica in table order; a reason's margin tie goes to the
scorer written first. A profile naming a plugin the reader does not know (or one it cannot build)
is replaced by the default profile.

**A reader in another process** (the swap test, `tests/contracts/test_routing_swap.py`) is
started as `<prefix> --url U`: the prefix is `OMNIA_INFER_ROUTE_READER_COMMAND` (a JSON argv list;
hidden, test only), `python -m tests.fakes.route_reader` by default, and the run's secret is in
`OMNIA_INFER_ROUTE_SECRET`. It long-polls `POST U/omnia.routing.v1.RouteTable/Watch` with the
secret as a bearer token, keeps the last table it holds and replaces it on a new epoch or a higher
version of the same epoch. Its stdin and stdout carry JSON lines:

- `{"op": "await", "epoch", "version"}`: answer `{"epoch", "version"}` of the table held, once it
  is of that epoch at that version or newer;
- `{"op": "route", "model", "mode", "body", "headers", "counts"}` (`counts` as in `decisions/`):
  answer `{"key", "reason", "epoch", "version"}`, `key` null for none, `reason` `saturated` for
  a refusal;
- `{"op": "stop"}`: exit 0.

It exits 2 on a 401 or a 404; when it cannot connect it tries again with a backoff and keeps
routing on its last table. It must ignore fields it does not know: the swap test's coordinator
adds some to every reply.

Python's runs: `tests/contracts/test_routing_*.py`. The golden files are regenerated with
`OMNIA_INFER_UPDATE_GOLDEN=1`; their diff is a change of the wire.
