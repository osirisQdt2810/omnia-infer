# A reference node agent in Go (CI only)

A minimal agent for `omnia.agent.v1`, written from the contract alone
(`contracts/omnia/agent/v1/agent.proto` and its `PROCESS.md`) with Go's standard library only. It
proves the contract is complete enough for a second implementation: CI builds it and runs
omnia-infer's agent swap suite (`tests/contracts/test_agent_swap.py` and
`tests/contracts/test_agent_swap_node.py`) against it, through `OMNIA_INFER_AGENT_COMMAND`. It is
never shipped, and nothing in omnia-infer imports or starts it otherwise.

What it does, as `PROCESS.md` says:

- its command line, its secret (`OMNIA_INFER_AGENT_SECRET`, removed from its environment, or
  `--token-file`), and its exit codes (0 stopped, 2 refused, 1 anything else);
- register, the one ordered report stream, the command long-poll, registering again when told;
- `place` (idempotent within an epoch; its own look before a start: the device, another user's
  processes, free memory, the port) and `unload`, with `SPAWNED`, `READY`, `FAILED`, `STOPPED`;
- devices from `--fake-devices` (it has no hardware probe), each with its eligibility;
- the drain (1.0): told to stop with `--drain-seconds` above 0, it reports `draining`, refuses
  new places and exits once it runs nothing; a second signal stops it at once;
- cut off for 3 leases: unload everything and exit 0 (a node agent keeps registering);
- a node agent: TLS to the coordinator (`--ca`), its platform (`<os>/<accelerator>`), the data
  port (`--data-listen`, TLS, the epoch's data token, `X-Omnia-Replica`, `X-Omnia-Unsent`), and
  a launch's `${OMNIA_HOME}`/`${OMNIA_MODELS}` made its own folders.

What it leaves out: real device probes, KV event relaying (`omnia.kv.v1`), host RAM checks,
holdings (it reports none installed) and engine load figures. It runs on Linux and macOS: on
Windows it builds, but holds an engine's processes in a process group, not a job object, so a
killed agent may leave an engine's children behind (CI runs it on Linux only).

It reads proto3 JSON as `agent.proto` asks of a reader (field names in lowerCamelCase too,
numbers quoted too, unknown fields ignored), follows no redirect (its bearer token would go with
it), and ends both of an epoch's loops before it registers again.

## Build and run the suite

```bash
cd contracts/reference/go-agent
go vet ./... && go test ./...
go build -ldflags "-X main.Version=$(python -c 'import omnia_infer; print(omnia_infer.__version__)')" -o /tmp/omnia-agent .
cd ../../..
OMNIA_INFER_AGENT_COMMAND='["/tmp/omnia-agent"]' python -m pytest tests/contracts/test_agent_swap.py tests/contracts/test_agent_swap_node.py
```

Its version must share the coordinator's `major.minor` (a node of another is refused), hence
the build flag.
