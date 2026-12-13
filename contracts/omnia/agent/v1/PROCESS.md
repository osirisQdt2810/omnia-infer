# The agent process contract (omnia.agent.v1)

`agent.proto` says what an agent and its coordinator send each other. This file says how an
agent process is started, stopped and kept honest, so that any executable that keeps both can
stand in for omnia-infer's own (the swap test, `tests/contracts/test_agent_swap.py`, runs the
same suite against whatever `OMNIA_INFER_AGENT_COMMAND` names).

## Started with

```
<agent executable> agent --coordinator URL --agent-id ID --slice NAME [--slice NAME]...
                         [--device N]... [--home DIR] [--models-dir DIR] [--fake-devices FILE]
                         [--drain-seconds S]
                         [--data-listen HOST:PORT [--data-url URL] [--tls-cert PEM --tls-key PEM]
                          [--ca PEM] [--token-file FILE]]
```

- `--coordinator URL`: the coordinator's control listener, e.g. `http://127.0.0.1:41234`. The
  calls are posted to `URL/omnia.agent.v1.AgentControl/<Method>`. It is `https` unless its
  host is a loopback address; plain `http` to any other host is exit 2.
- `--agent-id ID`: stable for the agent's life, unique on the coordinator (`nvidia-0`, `cpu`).
  A node agent's id is its node token's name.
- `--slice NAME`: a kind of device it owns (`nvidia`, `rocm`, `apple`, `vulkan`, `cpu`);
  repeated for several.
- `--device N`: a GPU index it owns; repeated; none means every one.
- `--home DIR`: where its logs and the engines' run logs go, and whose `[devices] exclusive` it
  reads. It takes no lock on it: the gateway holds the home.
- `--models-dir DIR`: where its weights live (default `<home>/models`).
- `--drain-seconds S` (1.0; default 120): how long being told to stop drains first (below);
  0 stops at once. `serve` starts its own agents (`--agents per-gpu`) with 0.
- `--fake-devices FILE` (test mode): report the devices FILE lists, a JSON list of `Device` in
  proto3 JSON, read again at each look, instead of probing the hardware (with several slices,
  each lists the devices of its own backend).

### A node agent (another machine's)

`--data-listen HOST:PORT` makes an agent a node agent: it runs on another machine, joins a
coordinator's `[nodes]` listener with a node token, and serves its replicas through a proxy on
that address (its data port).

- `--data-url URL`: the address the gateway reaches the proxy by, `https://host:port`. On a
  loopback address it may be left out: the proxy's own bound address is then advertised (port 0
  takes any free one).
- `--tls-cert PEM`, `--tls-key PEM`: the proxy's certificate and key. Required unless the data
  port is on a loopback address.
- `--ca PEM`: the CA the coordinator's certificate is checked against (the system's store when
  left out).
- `--token-file FILE`: the node token, read from FILE instead of the environment: again before
  each registration and once after a refusal, so a rotated token needs no restart.
- It registers with `data_url` (its proxy), `platform` (`<os>/<accelerator>`, e.g.
  `linux/cuda`) and a snapshot whose `installed` lists its prepared engines (with their modes)
  and the models whose weights are in its weights folder. A coordinator refuses (403) a node of
  another minor version or another platform, or under another name than its token's.

## Environment

- `OMNIA_INFER_AGENT_SECRET` (required, unless `--token-file` is given): the run's secret, or a
  node's token, sent as `Authorization: Bearer <secret>` on every call. The agent reads it and
  removes it from its environment, so no engine it starts inherits it. It is never in argv
  (which `ps` shows) and never logged.
- `OMNIA_INFER_AGENT_COMMAND` is the coordinator's, not the agent's: a JSON argv prefix the
  coordinator starts agents with in place of its own Python (test only).

## Exit codes

| Code | When |
|---|---|
| 0 | Stopped: told to (a signal below), or (this host's agent only) the coordinator unreachable for 3 leases. Every replica it ran was unloaded first. |
| 2 | Refused: no secret, a wrong or revoked one (401), a protocol version the coordinator does not serve (404), a node the coordinator does not take (403), or a flag that cannot be run (plain HTTP off loopback, a data port off loopback without TLS). Starting it again cannot help. |
| 1 | Anything else that ended it. |

## Signals

- POSIX: `SIGTERM` (and `SIGINT`, `SIGHUP`) means stop: drain (1.0), then unload every replica
  and exit 0.
- Windows: `CTRL_BREAK_EVENT` (and `CTRL_C_EVENT`) means the same. The coordinator starts each
  agent in a process group of its own, so the break reaches it alone. A coordinator with no
  console cannot send a break: it ends the agent's job object instead, and the agent's engines,
  in jobs nested in it, end with it (nothing is unloaded gracefully then).

**Drain (1.0).** With `--drain-seconds` above 0, the first stop signal drains: the agent keeps
reporting and polling, every snapshot carries `draining = true` (`Snapshot` field 5, also in a
registration made meanwhile), and it refuses any `place` with a `FAILED` event
(`REASON_CODE_START_FAILED`). The coordinator places nothing more on it, moves its replicas'
traffic elsewhere (starting a replica elsewhere when it can, never unloading anything for it)
and unloads each of its replicas once idle. The agent exits 0 once it runs no replica, or once
`--drain-seconds` have passed (it then unloads what is left), or once the coordinator has not
answered for a lease. Nothing is interrupted before that deadline. A second stop signal stops it
at once. Upgrading the nodes one at a time is then: stop a node's agent, wait for it to exit,
upgrade, start it; a coordinator and its nodes share a `major.minor` version (patches may
differ either way).

## Liveness

- It registers at start, with a snapshot of its whole state, and again whenever an answer
  carries `reregister`: command ids start over with each epoch.
- It reports every `heartbeat_seconds`, and at once when an event is queued; the report
  renews its lease. A report carries its queued events in the order they happened, then a
  snapshot taken after them.
- It long-polls for commands and skips any command id it has already carried out.
- No call waits longer than a lease beyond its own wait: a cut-off link is noticed within a
  lease.
- With no answer from the coordinator for 3 leases, it unloads everything and exits 0. A node
  agent does not exit (nothing on its machine would start it again): it unloads everything and
  keeps registering, each pause twice the last, up to 10 s.

## Its engines

- Each engine runs as a process tree that dies with the agent: on POSIX a process group (a
  session) of its own, whose leader's pid the agent reports in `SPAWNED` and in each snapshot;
  on Windows a job object, nested in the agent's own, that closes when the agent dies.
- If the agent dies on POSIX, the coordinator kills the groups it last reported
  (`end_orphans`); an engine spawned in the instant before its pid was reported is the one gap.
- `unload` ends the whole tree (terminate, then kill after a grace period) and reports
  `STOPPED` only once nothing of it is left.
- Before a `place` it looks itself: the device must be one of its own, eligible, and have
  `launch.device_mib` free when that is known; otherwise `FAILED` with
  `REASON_CODE_IN_USE_BY_ANOTHER_USER`, `REASON_CODE_INSUFFICIENT_MEMORY` or
  `REASON_CODE_START_FAILED`, and nothing is started. A launch without `health_path` or
  `ready_timeout_seconds` is `REASON_CODE_INVALID_LAUNCH`.
- `place` is idempotent on `(replica_id, generation)`; an `unload` of a run it does not hold
  only reports `STOPPED`.
- A launch whose `kv_events` names a loopback endpoint (0.17): before starting, its port must be
  free too, else `REASON_CODE_PORT_IN_USE`; once the run is `READY` the agent listens there
  (the engine's ZeroMQ publisher dials it), keys each batch with omnia's block keys and posts
  them to `POST /omnia.kv.v1.KvEvents/Publish` (`contracts/omnia/kv/v1/kv.proto`) under its
  epoch, every 100 ms while there are any; each stream's first batch of an epoch, and its first
  after a gap, carries `reset`. An answer with `reregister`, or a batch not taken, resets the
  streams it held.

## A node agent's data port

The gateway never reaches a node's engines: every request goes to its proxy.

- **Headers in:** `Authorization: Bearer <data_token>`, the token of the agent's current lease
  (`Lease.data_token`, new at each registration, compared in constant time; none before the
  first, when everything is `401`; a request with two `Authorization` headers is `401` too),
  and `X-Omnia-Replica: <replica_id>/<generation>`. The gateway never forwards its caller's
  credentials (`Authorization`, `Cookie`, `X-Api-Key`).
- **Unsent:** `503` with `X-Omnia-Unsent: 1` when that run is not the agent's current one, is
  not running, or its engine refused the connection. Nothing reached an engine: the gateway
  may send the request again. Any other answer is the engine's, passed on as it is.
- **Forwarded:** the method, path, query and body to the run's engine on `127.0.0.1:<port>`,
  without the hop-by-hop headers (`Connection`, `Keep-Alive`, `TE`, `Upgrade`,
  `Proxy-Authorization`, ...), `Host`, `Content-Length`, `Authorization` and `X-Omnia-Replica`.
- **Streaming:** the engine's answer is passed back chunk by chunk, as it comes.
- **Disconnect:** when the gateway goes away mid-answer, the engine's response is closed at
  once, so the engine stops generating.

## A node agent's launches

A launch sent to a node is host-neutral: the coordinator's home and weights folders in its
argv, its env values and its library folders are `${OMNIA_HOME}` and `${OMNIA_MODELS}`. The node
puts its own folders in their place (`--home`, `--models-dir`) before it starts anything. Every
engine a node starts carries `OMNIA_INFER_AGENT_RUN=<agent_id>` in its environment.

## Orphans on a node

A node agent owns its id on its home for its whole life (an OS lock on
`<home>/runtime/agent-<agent_id>.lock`): a second one with the same id and home exits 1 before it
touches anything. It writes down the process group leader of each engine it starts
(`<home>/runtime/agent-<agent_id>.pids`) and forgets it once the engine is stopped. At start
it ends the groups still written down, on Linux only and only a group one of whose processes
carries its `OMNIA_INFER_AGENT_RUN` mark; then it clears the file. On Windows the engines' jobs,
nested in the agent's own, already ended with it. On macOS nothing is swept (a known gap): a
service manager that ends the agent's whole control group once the agent has stopped is the
recommended way to run a node agent anywhere: systemd's `KillMode=mixed`, which signals the
agent alone first so its engines answer while it drains (1.0; `control-group` would signal the
engines at once too), then ends whatever of the unit is left.
