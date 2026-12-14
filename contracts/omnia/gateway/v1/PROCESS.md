# The gateway worker process contract (omnia.gateway.v1)

`gateway.proto` says what a gateway worker and its supervisor send each other. This file says
how a worker process is started, stopped and kept honest, so that any executable that keeps both
can stand in for omnia-infer's own (the swap test, `tests/contracts/test_gateway_swap.py`, runs
the gateway cluster suite against whatever `OMNIA_INFER_GATEWAY_COMMAND` names).

omnia-infer ships two such executables (1.1, docs/architecture.md D44): its own Python worker
(`omnia-infer gateway`) and a native one written from this contract in Go
(`native/go/gateway-worker`), started when the server's `[gateway] worker = "go"`. Each reports
the supervisor's exact version in `Hello` (the native binary is built for one release, keyed by
it), so a worker of another version is refused there; nothing on the wire tells them apart.

A worker serves the public `/v1` requests that reach a model; it relays every other request to
the supervisor unchanged. It holds no configuration and no state of its own beyond its
connections: what it needs it reads from the supervisor (the route table, quota leases, the
`Welcome`), and from the home's token file.

A worker never tokenises (since 0.19, D31). Where a request's row has a routing profile, lists a
replica, and a replica streams KV events (`kv_block_tokens` above 0), and the request has a full
prompt chunk or token ids, its `Admit` carries the request itself as `prompt` (`PromptInput`:
the path and the body, when the body is UTF-8, at most 1 MiB, and the `Admit` written as JSON at
most 3 MiB); the supervisor keys it in its own tokenizer lanes before it admits it. A worker
that computes block keys itself may still send them in `digest.blocks`: they are used as given,
and its `prompt` is then not read.

## Started with

```
<gateway executable> gateway --worker-id ID --channel HOST:PORT --control URL --admin URL
                             --home DIR [--listen-fd FD]
```

- `--worker-id ID`: `gw-0` to `gw-{2N-1}` for N workers: unique on the supervisor at any time,
  stable across a restart. Slot `i` runs as `gw-i` or `gw-(i+N)`, the two taking turns at each
  recycle, so a replacement never shares a stream id with the worker it replaces (1.0).
- `--channel HOST:PORT`: the supervisor's gateway channel, a loopback TCP port. The worker
  opens one connection and says `Hello` (its id, its pid, its version, protocol 1, the secret).
- `--control URL`: the supervisor's control listener: the route table's `Watch`
  (`URL/omnia.routing.v1.RouteTable/Watch`, long-polled) and, under tenancy, the quota
  `Lease` (`URL/omnia.quota.v1.Quota/Lease`, every second), each with the secret as a bearer
  token.
- `--admin URL`: where every request the worker does not serve itself is relayed, its
  `X-Forwarded-For` kept as the client sent it (added, the client's address, when absent).
- `--home DIR`: whose `state/tokens.json` it checks tokens against (read again when it
  changes). It takes no lock on the home: the supervisor holds it.
- `--listen-fd FD` (POSIX): the listening socket, inherited; it accepts on it. On Windows the
  socket comes in `Welcome.listen_share` instead (`socket.share` for the worker's pid, base64).

The worker serves `POST` to the `/v1` routes that reach a model, and `GET /health`; it relays
everything else.

## Environment

- `OMNIA_INFER_GATEWAY_SECRET` (required): the run's secret. The worker reads it and removes it
  from its environment. It is never in argv and never logged.
- `OMNIA_INFER_LOG_FORMAT`: `text` or `json`, as the supervisor's own; each line is tagged with
  the worker's id (`[gw-1]` in text, a `process` field in JSON lines).
- `OMNIA_INFER_GATEWAY_COMMAND` is the supervisor's, not the worker's: a JSON argv prefix the
  supervisor starts workers with in place of its own Python (test only).

## Exit codes

| Code | When |
|---|---|
| 0 | Drained: told to (`Drain`), or the supervisor is gone (the channel's end). Every request it had accepted was answered first. |
| 2 | Refused: no secret; the channel closed before `Welcome` (a wrong secret, protocol or version); 401 or 404 from `Watch` or `Lease`. Starting it again cannot help. |
| 1 | Anything else that ended it: no route table within 5 s of `Welcome`, a socket it cannot adopt. |
| 4 | Its listener is lost (POSIX): an accept failed on the shared socket ("Accept failed on a socket", which closes the worker's copy). Every request it had accepted was answered first; it is started again (1.0). On Windows a worker never exits for the expected `WinError 87` (above); any other accept failure exits 4 there too, and the supervisor rebinds. |

## Drain

On `Drain` the worker stops accepting at once, waits (up to 5 s) for every connection it has
accepted to send its request, answers every request (streams to their end, with no time limit),
sends its metrics one last time (an unasked `MetricsSnapshot`, call 0, 1.0), says `Bye` and
exits 0. The supervisor drains every worker first when it is told to stop
(SIGTERM, SIGHUP, `--exit-with-stdin`), waits for each to exit, and only then stops its agents
and models. A second signal to the supervisor kills the workers.

**Recycle (1.0).** `POST /admin/gateway/recycle` replaces the workers one at a time: slot `i`'s
replacement is started under the slot's other id, and only once it says `Ready` is the old one
sent `Drain` (one not ready within 60 s ends the recycle, the old worker kept). No request fails:
the old worker finishes what it accepted, the new one accepts on the same socket. On Windows a
recycle is a rebind (below).

**Windows (1.0).** A worker that accepts with overlapped `AcceptEx` (asyncio's default loop there)
ties the shared socket to its completion port: the first worker to accept holds it, every other
worker's first accept fails (`WinError 87`), and such a worker must not exit for it: it serves on
what it holds, idle. Once the holder is gone no process can accept, so on Windows the supervisor
rebinds when any worker exits: it sends `Drain` to every worker, closes its copy of the socket,
binds the same address again (every 50 ms, for up to 30 s, while the old workers close theirs) and
starts N new workers under their slots' other ids, given the new socket in `Welcome`; old workers
are never started again. If the address cannot be bound again in 30 s the supervisor drains and
exits 3 (`PORT_IN_USE`). Elsewhere an exit (4 included) restarts that worker alone.

## Liveness

- The supervisor pings every second; a worker answers each `Ping` with a `Pong` of the same
  `seq`. One that has said `Ready` and not answered for 5 s since (15 s on Windows; stopped, or
  its loop stalled), or one not ready within 60 s of its start, is killed and started again:
  fenced. (1.0: a worker still starting is not held to it, nor is any worker while the
  supervisor's own loop stalled.)
- A worker that exits, or whose stream ends, is forgotten at once: every ticket it held is
  released, every stream it relayed is ended, and its quota holdings are dropped. Only the
  connections it had accepted fail. It is started again after 1 s, doubling to 30 s while it
  keeps failing before it says `Ready` (on Windows every worker is replaced instead: above).
- Its version must equal the supervisor's, and its protocol be 1.
- POSIX: each worker runs in a session of its own (a terminal's SIGINT reaches only the
  supervisor) and is given the listening socket's descriptor alone. Windows: each runs in the
  supervisor's job object, so it ends with the supervisor whatever ends that.
