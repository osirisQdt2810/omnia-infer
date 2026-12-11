# Conformance vectors: omnia.agent.v1

What any implementation of either side of the agent protocol must do with these bytes
(`../../../omnia/agent/v1/agent.proto`, docs/architecture.md D16). Each file is plain JSON, so
a peer in any language can replay them.

| Folder | Holds | A reader must |
|---|---|---|
| `messages/` | one canonical encoding per message (golden files; `WorkerLaunch.kv_events.json`, 0.17, a launch whose engine publishes KV events) | decode it to the same values, and write those values back byte-equal after sorting keys |
| `tolerant/` | `input` a reader must accept, and the canonical form it reads as (`expected`) | read `input` and write `expected` |
| `invalid/` | `input` a reader must refuse, and why (`reason`) | refuse it |
| `scenarios/` | scripted exchanges with a coordinator, one JSON line per call | answer each `call` with `status` and a reply holding `reply` |

A scenario line is a call (`call`: the path; `body`, or `raw` text; `secret`: omitted for the
right one, else the bearer to send), or `advance_leases`: let that many lease periods pass on
the coordinator's clock (and let it notice expired leases). A scenario of the nodes' listener
(other machines' agents) has a header line: `credentials` (`node:<name>`, one node token
issued for each), `terms` (the coordinator's `version` (`major.minor`) and `platform`) and
`node_lease_seconds`; its calls carry the first node's token, or the one `as` names, and its
`advance_leases` counts node leases. `reply` must be contained in the
answer; `reply_keys`, when given, must be exactly its keys. A replay starts the coordinator's
epochs at 1 (a running coordinator starts them at a random base, so the epochs of a node that
outlived a restart are never reused).

The agent's own side (what it sends, in which order, when it exits) is the swap suite,
`tests/contracts/test_agent_swap.py`, run against any agent executable through
`OMNIA_INFER_AGENT_COMMAND`. Python's runs: `tests/contracts/`. The golden files are
regenerated with `OMNIA_INFER_UPDATE_GOLDEN=1`; their diff is a change of the wire.
