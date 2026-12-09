# The agent process contract (omnia.agent.v1)

`agent.proto` says what an agent and its coordinator send each other. This file says how an
agent process is started, stopped and kept honest, so that any executable that keeps both can
stand in for omnia-infer's own (the swap test, `tests/contracts/test_agent_swap.py`, runs the
same suite against whatever `OMNIA_INFER_AGENT_COMMAND` names).

## Started with

```
<agent executable> agent --coordinator URL --agent-id ID --slice NAME [--device N]...
                         [--home DIR] [--fake-devices FILE]
```

- `--coordinator URL`: the coordinator's control listener, e.g. `http://127.0.0.1:41234`. The
  calls are posted to `URL/omnia.agent.v1.AgentControl/<Method>`.
- `--agent-id ID`: stable for the agent's life, unique on the coordinator (`nvidia-0`, `cpu`).
- `--slice NAME`: the kind of device it owns (`nvidia`, `rocm`, `apple`, `vulkan`, `cpu`).
- `--device N`: a device index of that slice it owns; repeated; none means every one.
- `--home DIR`: where its logs and the engines' run logs go, and whose `[devices] exclusive` it
  reads. It takes no lock on it: the gateway holds the home.
- `--fake-devices FILE` (test mode): report the devices FILE lists, a JSON list of `Device` in
  proto3 JSON, read again at each look, instead of probing the hardware.

## Environment

- `OMNIA_INFER_AGENT_SECRET` (required): the run's secret, sent as `Authorization: Bearer
  <secret>` on every call. The agent reads it and removes it from its environment, so no engine
  it starts inherits it. It is never in argv (which `ps` shows) and never logged.
- `OMNIA_INFER_AGENT_COMMAND` is the coordinator's, not the agent's: a JSON argv prefix the
  coordinator starts agents with in place of its own Python (test only).

## Exit codes

| Code | When |
|---|---|
| 0 | Stopped: told to (a signal below), or the coordinator unreachable for 3 leases. Every replica it ran was unloaded first. |
| 2 | Refused: no secret, a wrong one (401), or a protocol version the coordinator does not serve (404). Starting it again cannot help. |
| 1 | Anything else that ended it. |

## Signals

- POSIX: `SIGTERM` (and `SIGINT`, `SIGHUP`) means unload every replica, then exit 0.
- Windows: `CTRL_BREAK_EVENT` (and `CTRL_C_EVENT`) means the same. The coordinator starts each
  agent in a process group of its own, so the break reaches it alone. A coordinator with no
  console cannot send a break: it ends the agent's job object instead, and the agent's engines,
  in jobs nested in it, end with it (nothing is unloaded gracefully then).

## Liveness

- It registers at start, with a snapshot of its whole state, and again whenever an answer
  carries `reregister`: command ids start over with each epoch.
- It reports every `heartbeat_seconds`, and at once when an event is queued; the report
  renews its lease. A report carries its queued events in the order they happened, then a
  snapshot taken after them.
- It long-polls for commands and skips any command id it has already carried out.
- No call waits longer than a lease beyond its own wait: a cut-off link is noticed within a
  lease.
- With no answer from the coordinator for 3 leases, it unloads everything and exits 0.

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
