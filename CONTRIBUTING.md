# Contributing

## Running the checks

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,kv]" ruff
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

The `[kv]` extra (`tokenizers`, `jinja2`: the routing process's tokenizer, 0.19; and
`omnia-infer-kv`, the native KV keys, 1.1) is a server's only; the suite passes without it too (its tests are skipped), as one CI leg proves. The tests
need no GPU and no model: engines run against fake probes and fake processes
(`tests/fakes/` holds a fake engine server, run as a real process too, a fake node agent, a
fake cluster of real agent processes over fake GPUs, and a cluster of "machines": node agent
processes over TLS from a throwaway CA, `trustme`, a dev dependency only), and the Windows-only tests run real
processes on the Windows CI leg.

`native/rust/kv-keys` (1.1, D43) is the KV keys and index in Rust, the `omnia-infer-kv` wheel.
In that folder, with the toolchain its `rust-toolchain.toml` names (rendered from the
manifest): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (and again with
`--features python`) and `cargo test` (the `kv.v1` vectors, no Python needed); `maturin build
--release` builds the wheel. Installed, it runs every KV test (their `rust` cases, among them the
differential tests against the Python oracle). Without it those cases are skipped and the suite
runs on Python alone, as CI's `test` legs do; its `native/rust/kv-keys` module in CI's `Native`
job runs both on three OSes.

**Native modules in CI.** Every native module (a Rust crate under `native/rust/`, a Go program
under `native/go/`, an extension under `extensions/`: the op library `extensions/kernels/` and each
engine's `extensions/<engine>/`) is run by one `Native (<os>)` job per OS (ubuntu, macos, windows),
which runs `python -m scripts.ci.native` (D39). Each module declares itself in a `ci.toml` beside
its sources: its `toolchain` (`rust`, `go` or `python`), the `os` list it runs on, the `paths`
outside its folder a change to which affects it, an optional `isolated = true` (a venv of its own,
for a Python module that must not share the job's), `[env]`, `[commands]` by stage (`setup`,
`format`, `lint`, `test`, `build`, `check`, in that order; a command is a bash string, or `{ run =
"...", os = ["ubuntu"] }`), and an optional `[release]` (what `release.yml` builds of it: `bundle`,
commands writing its files for the release kits, or `[release.pypi]`, maturin wheels for PyPI on
omnia-infer's tag or on a `tag` of its own; "Releasing", below). Commands run in the module's
folder with `$REPO`, `$MODULE`, `$OMNIA_CI_OUT` (a scratch folder of its own), `$OMNIA_CI_DIST`
(release builds only) and `$EXE` (`.exe` on Windows) set; `scripts/ci/native/descriptor.py` and
`release/spec.py` have the schema. The Test plan selects the modules a PR affects (a changed file
in the module's folder or under its `paths`; every module for a change to `scripts/ci/`,
`pr-pipeline.yml` or `pyproject.toml`), the job sets up Rust or Go only when a selected module
needs it, runs each module in its own log group (its first failing command ends that module, not
the run) and writes a pass/fail row per module to the run's summary. **A new native module is a
descriptor:** add its `ci.toml` in a folder those globs find (`native/<lang>/<module>/`,
`extensions/<name>/`), with no workflow edit; a new toolchain is the one exception (a setup step in
the job and a value the descriptor accepts). To run one module locally: `python -m
scripts.ci.native run --os macos --modules '["extensions/kernels"]'`.

**Environment knobs** live in `src/omnia_infer/envs.py` (stdlib only, read lazily as
`envs.NAME` at every access; an unset or malformed value is the default, never an error; where
a knob overlaps a config field the env wins). A new knob is one entry there, with its values in
a comment; the older `os.environ` reads move there as their code is touched.

- `OMNIA_INFER_KV_KEYS` = `auto` (default) | `python` | `rust`: which `KvKeys` implementation
  keys prompts, holds the pools' KV indexes and maps an agent's engine hashes (D43). `auto`
  takes Rust when the `omnia-infer-kv` wheel imports, else Python; `rust` without the wheel
  logs a warning and runs Python; `python` forces the oracle (CI's fallback leg).
- `OMNIA_INFER_GATEWAY_WORKER` = `python` | `go` (unset: the config's): which `GatewayWorker` a
  multi-process gateway runs (D44), over `[gateway] worker`; `go` whose binary cannot be had
  logs a warning and runs Python.
- `OMNIA_INFER_ARTIFACTS_DIR`: a folder of released artifacts by file name, read before any
  download (the native gateway worker's binary on an offline host).
- `OMNIA_INFER_STT_STREAMING` = `auto` (default) | `native` | `redecode`: which `Streamer` a
  speech model's live transcription runs (D50), put on the worker's command line as
  `--streaming`. `auto` takes the engine's measured winner (`Recogniser.auto_streamer`:
  redecode for parakeet-mlx, native for NeMo); `native` where an engine has none logs a line
  and redecodes.
- `OMNIA_INFER_OCR_READER` = `auto` (default) | `native` | `model`: which `Reader` an OCR model's
  worker reads pages with (D51), put on its command line as `--reader`. `auto` takes the native
  one where it loads (Apple's Vision on macOS), else the model (PP-OCRv6 on ONNX Runtime);
  `native` where there is none logs a line and reads with the model.
- `OMNIA_INFER_VAD_DETECTOR` = `auto` (default) | `silero`: which `VoiceDetector` a
  voice-activity model's worker listens with (D52), put on its command line as `--detector`;
  `auto` takes the first registered one that runs on this machine.

## Privacy

This repository is public: its files, commit messages, PR titles, bodies and comments, CI review
comments and release notes. Never put in any of them company information (an employer's names,
domains, products, internal repositories or hosts), personal information (real names, OS user
names, home paths, personal e-mail addresses (only the GitHub noreply one), IP addresses, host
names, other people's user names), or the maintainer's personal or professional background. Use
neutral stand-ins: `work.example.com`, `home-server`, `/home/someone`, `/Users/learner`, the
documentation address ranges (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`). Check the diff and
the PR body before every push.

Two guards back this up. `tests/architecture/test_no_private_data.py` fails on a home folder,
an IP address, an e-mail address or a tunnel host that is not a stand-in. Specific private words
are never listed in the repository, not even hashed (a short word's hash is reversed in seconds).
The `private-denylist` pre-commit hook (`pre-commit install`) blocks a
commit whose added lines or message hold a word from the git-ignored
`archive/private-denylist.txt`, where the maintainer keeps such words locally.

## Code layout

The package is a tree of small packages, each named after one responsibility. A package's
`__init__.py` says what it is for, lists its modules, and re-exports its public names (a few
import nothing at all, below); callers import from the package or from the module that names
the thing.

One package, one distribution. `omnia_infer.client` is the stdlib-only wire contract
(dataclasses, a `Codec`, `InferClient`/`AdminClient`, imported as
`from omnia_infer.client import InferClient, AdminClient`); everything else is the gateway, built
on it. Beside it, `extensions/kernels/` and `extensions/<engine>/` are wheels of their own,
installed into an engine's venv and never imported by the gateway ("Kernels and extensions",
below).

**The repository's tools** are `scripts/`, a package grouped by job, one tool a module, each run
from the checkout as `python -m scripts.<group>.<tool>`: `build/` (`gateway_worker`, `wheels`,
`bundle`: the release kits; `sound_alikes`: the table `GET /v1/audio/neighbours` reads), `deps/` (`lock_engines`), `bench/` (`mac_engines`, `stt_models`, `stt_streaming`, `ocr_engines`,
`memory`), `contracts/` (`record_gateway_http`,
`record_templates`), `ci/` (`native`, `private_denylist`) and `server/` (`install.sh`, `run.sh`,
`smoke_test.sh`). Their tests mirror them under `tests/scripts/`. None of it
ships in the package.

**What Omnia vendors:** exactly `omnia_infer/__init__.py` plus `omnia_infer/client/`, copied into
the add-on, where Anki's interpreter has none of the gateway's dependencies. So those files import
only the stdlib and `omnia_infer.client`, and `__init__.py` holds `__version__` (its one place;
`pyproject.toml` reads it from there) and imports nothing.

```
src/omnia_infer/
├── __init__.py            __version__ and the layer map; imports nothing (copied into engine envs,
│                          and vendored by Omnia with client/)
├── __main__.py            python -m omnia_infer → cli.main()
├── cli.py                 the omnia-infer command: CommandLine, JsonErrorParser, main()
├── envs.py                OUTSIDE THE CHAIN · environment knobs read lazily (envs.NAME); stdlib
│                          only, every layer may import it
├── client/                OUTSIDE THE CHAIN · the API contract, stdlib only; every layer may
│   │                      import it, and it imports nothing of the gateway
│   ├── api_paths.py       ApiPaths: every HTTP path
│   ├── codec.py           Codec, CodecError: tolerant dataclass <-> JSON
│   ├── errors.py          ErrorCode, ErrorBody, InferError: the stable error codes and body
│   ├── transport.py       Transport (Protocol), UrllibTransport, JsonExchange
│   ├── streaming/         WebSocket, TranscriptStream: a live transcription (1.5, stdlib)
│   ├── inference.py       InferClient: the /v1 surface
│   ├── admin.py           AdminClient: the /admin surface
│   └── schemas/           values; openai/ and admin/ (every request/response shape)
├── core/                  L0 · infrastructure; imports nothing in omnia_infer outside core and client
│   ├── registry.py        Registry[T]: the one name → class mechanism
│   ├── errors.py          ConfigError; InferFailure (code + HTTP status) and the generic refusals
│   ├── multipart_form.py  MultipartForm, FormError (stdlib only; shared with workers)
│   ├── wire.py            ProtoJson, WireSchema, WireError: dataclasses as proto3 JSON (D10)
│   ├── envelope.py        Envelope, EnvelopeError: Connect envelopes on a stream (D30)
│   ├── home/              resolver, layout, lock, tables/ (document, devices, models, routing,
│   │                      cluster: one store per [table]), hand_models, tenants ([tenants]: who
│   │                      shares the server, on what terms)
│   ├── process/           tree, loopback_port, library_path, output; posix_group/ windows_job/
│   ├── telemetry/         instruments, exposition (MetricRegistry: Prometheus text),
│   │                      request_context (X-Request-Id), log_format (text / JSON lines),
│   │                      merge (MergedExposition: several processes' /metrics as one)
│   ├── kv_keys/           contract (KvKeys, the ABC), chain, selector (OMNIA_INFER_KV_KEYS; D43);
│   │                      pure/ (PythonKvKeys, the oracle: oracle, index, keyer), rust/
│   │                      (RustKvKeys, the wheel)
│   └── deps/              manifest, impact, render, checks: deploy/deps/manifest.toml read
│                          strictly, what a pin reaches, the generated pins modules, the
│                          offline checks (D39; a repository tool, see Dependencies)
├── devices/               L1 · where a model can run
│   ├── probe.py           Device, DeviceError, DeviceProbe; DEVICE_PROBES, register_device_probe
│   ├── support.py         Support, Reason
│   ├── machine_probe.py   MachineProbe: every registered probe → one MachineReport
│   ├── machine/           host, adapters, cpu_load, report, environment, checks, hardware
│   │                      (each device's vendor bandwidth and FP16 figures, by name)
│   └── probes/            apple, cpu, nvidia, rocm, vulkan (imported by detect()/Container only)
├── inference/             grouping: everything that turns a pinned model into a running one
│   ├── engines/           L2 · base (Engine, the kind bases, ENGINES), launch, options,
│   │                      platform_build, requirements, pins (generated, D39); text/ stt/
│   │                      (also silero, the vad kind's, 1.7) tts/ embeddings/
│   │                      image/ (also rapidocr, the ocr kind's, 1.6);
│   │                      kv/ (an engine's KV events to omnia.kv.v1: keys, events, the
│   │                      MessagePack and ZMTP readers, batches, source); locks/ (package data)
│   ├── catalog/           L2 · models; entries/ (data; weights generated, D39); offer/ (what
│   │                      this server offers)
│   ├── agents/            L2 · the node-agent seam: messages (wire-ready values), node
│   │                      (NodeAgent), supervisor (SupervisingAgent), local/ (LocalAgent: this
│   │                      machine, in-process), protocol (the agent protocol v1), kv_relay
│   │                      (KvRelay: its engines' KV events, keyed and relayed);
│   │                      coordinator/ (directory, session, run, remote, fleet,
│   │                      dataplane: the routes to other machines' proxies) and host/
│   │                      (runtime, link, book, proxy: a node's data port, ledger: its
│   │                      orphans): its two sides, apart
│   ├── install/           L3 · engine, model, disk_space; state/ (+ holdings: what a node
│   │                      reports installed), env/, fetch/
│   ├── serving/           L3 · model_manager (the coordinator), publisher (its route table),
│   │                      ledger (its quota ledger), kv_feed (the KV events into the routers),
│   │                      broker (AdmissionBroker: central admission for gateway workers),
│   │                      metrics; gateway/ (a gateway worker's side: messages (omnia.gateway.v1),
│   │                      channel (its supervisor stream), links (the watched route table,
│   │                      leased quotas), sender, forwarder, relay); replicas/ (worker, pool,
│   │                      forwarding, request_queue, fairness: fair
│   │                      admission across tenants); prompts/ (0.19: a prompt's tokens for
│   │                      precise routing: files, render, segments (the PrefixStore), local,
│   │                      pool (the tokenizer lanes), keyer, engine (its /tokenize));
│   │                      scheduling/ (placement, agent_views, idle_reaper); routing/ (base,
│   │                      request, affinity, kv_index, saturation, router, chooser; filters/
│   │                      scorers/ pickers/,
│   │                      one plugin per module; table/: the route table's messages and
│   │                      RouteTableSource); quota/ (terms, bucket, source, gate, usage: the
│   │                      gateway's side of tenants' quotas, the quota.v1 messages)
│   └── bench/             L1 · measuring any OpenAI-compatible endpoint from outside: plan,
│                          endpoint, timing, runner, summary, report
├── server/                grouping: the gateway's application, HTTP and wiring
│   ├── services/          L4 · failures, inference, installed_models, pool_factory, metrics,
│   │                      agent_control; speech/ (sound_alikes with data/, its table, 1.3;
│   │                      worker_stream: a live recording's calls to its worker; streams/:
│   │                      transcript, 1.5, and activity, 1.7); admin/; jobs/; tenancy/ (tokens, tenants, books,
│   │                      metrics: who a request is for, and what each may use); gateway/
│   │                      (channel: the supervisor's end of its workers' streams; resolver:
│   │                      a worker's model resolver over the watched table)
│   ├── api/               L5 · app, dependencies, telemetry (the outermost middleware: request
│   │                      id, request metrics, access line), agent_app (the agents' control
│   │                      listener), gateway_worker (a gateway worker's hot app), audio_socket (one live audio WebSocket); policy/ (access, scopes, limits, errors); routes/openai/
│   │                      and routes/admin/ (one router per resource; control.py holds the
│   │                      operator's views: status, routes, nodes)
│   └── bootstrap/         L6 · container, runner, listener (one more app on a socket of its
│                          own, with TLS); gateway/ (shape: Gateway; single/, multi/: its
│                          two shapes; fleet: the workers' lifecycle; handoff: the shared
│                          socket); gateway_workers/ (worker: GatewayWorker; selector;
│                          python/, go/); commands/ (subcommand, COMMANDS; admin/: init, models,
│                          engines, home_write; node/: serve, agent, gateway, fake_engine,
│                          fake_cache; tools/: tokens, devices, openapi, bench, deps)
└── workers/               ENGINE-SIDE: server, pinned_files; stt/ tts/ embeddings/ image/ ocr/
                           vad/,
                           each a runnable package (__main__.py → app.main()); stt/ also
                           holds stream_sessions (a live transcription's calls, 1.5) and
                           streaming/ (the Streamer ABC, redecode/); ocr/ (1.6) holds
                           layout/ (reading order) and readers/ (the Reader ABC: ppocr/,
                           apple/); vad/ (1.7) holds sessions, resampler and detectors/ (the
                           VoiceDetector ABC: silero/)
```

**`native/`** holds what omnia-infer builds in another language, one folder per language and
program, never imported by the Python package: `native/go/gateway-worker/` (1.1, D44) is the Go
gateway worker, a Go module of its own (standard library only), laid out like the package:
`main.go` (argv, environment, exit codes) and `worker.go` (the lifecycle of `PROCESS.md`) at its
root, and `internal/` packages by responsibility, each at most 7 files beside its tests:
`pyjson` (JSON as CPython's `json` reads and writes it), `wire` (envelopes and proto3 JSON of
gateway.v1, routing.v1 and quota.v1), `digest` (D21's canonical text, BLAKE2b-64), `channel` (the
gateway channel), `control` (the route table's watch, the quota gate), `access` (tokens, scopes,
lockout), `metrics`, `serve` (the HTTP side and the relay), `listen` (adopting the shared socket,
POSIX and Windows) and `logline`. Its Go tests sit beside the code and replay the repository's own
vectors (`contracts/conformance/`).

The rules, each checked by `tests/architecture/` (every check also proves, on a small synthetic
tree, that it reports a planted violation):

- **Naming** (`test_naming.py`). A module's name never ends with a word its package path already
  says (no `jobs/warm_job.py`, no `services/token_service.py`); at most two sibling modules share
  a first or a last `_`-word (a word most siblings carry belongs in the path); no module or
  package uses a stdlib name, or the name of a third-party package it or a sibling imports; no
  `*_main.py` — a runnable package has a `__main__.py` shim of at most 10 lines calling
  `main()`, and only a `__main__.py` runs as `__main__`; no grab bags (`utils`, `helpers`,
  `misc`, `common`, `lib`, `shared`); the module holding the ABCs a package's implementations
  subclass is named after the concept (`gateway/shape.py`, `commands/subcommand.py`,
  `phonemes/phonemizer.py`), and `base.py` only where no such name fits (N1 forbids
  `engines/engine.py`); a registered extension's module is named after its key
  (`engines/text/llamacpp.py` for `"llamacpp"`, `commands/node/serve.py` for `serve`;
  `tts/viettts.py` for `"viet_tts"` and `commands/tools/tokens.py` for `token` are the two forced
  exceptions).
- **Size** (`test_package_size.py`, `test_module_length.py`). At most 7 modules per package
  (`__main__.py` counts, `__init__.py` does not) and 6 subpackages; at most 4 package levels
  below `omnia_infer/`; at most 600 lines per module; a leaf package holds a single module only
  as one of a family mirroring a fixed axis (`inference/engines/{embeddings,image}`, or an
  implementation of its parent's contract, below); the
  grouping packages (`inference/`, `server/`, `server/api/routes/`) hold only subpackages; every
  `__init__.py` has a docstring listing its modules and re-exports its public names in
  `__all__` — except the root, `core/`, `server/bootstrap/`, `server/services/`, `workers/` and
  `client/schemas/` (each shape imported by its own module), which import nothing. A module
  declares no `__all__` of its own: its package's says what is public (S8).
- **Merging** (`test_merging.py`). A module under 40 lines that exactly one sibling imports,
  and nothing else does, is merged into that sibling — one-per-module extensions (an engine, a
  probe, a command, an API route's router, a job step, a request router's filter, scorer or
  picker) and catalog data are exempt. Value objects,
  exceptions and small helpers of one family share the family's module, an exception beside
  the code that raises it; a module holding several public classes names them in its docstring.
- **Implementations** (`test_implementations.py`, I1; Omnia's R17). A package that defines an
  interface (an ABC, found by what it is, whatever its module is called) holds only that
  contract, its registry and the modules its implementations share. Every implementation is a
  subpackage of its own, even a small one: its `__init__.py` exports the class, its private
  modules sit inside (`core/kv_keys/pure/`, `server/bootstrap/gateway/single/`,
  `server/services/jobs/calibrate/`, `workers/stt/recognisers/parakeet/`). Where the depth and
  size limits leave no room for that, the implementations sit in family packages beside the
  contract, one module each and no contract of their own
  (`server/bootstrap/commands/{admin,node,tools}/`, `inference/engines/text/`,
  `inference/serving/routing/filters/`). A subclass that other classes subclass in turn is
  shared and may stay beside the contract; a `Protocol` is no contract here.
- **Layers** (`test_layers.py`). `core` → `devices` →
  `inference.engines`/`inference.catalog`/`inference.agents` →
  `inference.install`/`inference.serving` → `server.services` → `server.api` →
  `server.bootstrap` → `cli`: a module-level import reaches only its own unit or an earlier
  layer. `client` is outside the chain: every layer may import it. Strictly (even under
  `TYPE_CHECKING`, and the client aside): `core` imports nothing outside `core`;
  `devices` only `core` (`devices/machine` only `core`); `inference.bench` only `core` (it
  sits beside `devices`, a client of any endpoint, never of the gateway's own code);
  `inference.engines` only `core` and `devices`; `inference.catalog` also `inference.engines`;
  `inference.agents` only `core`,
  `devices` and `inference.engines` (an agent never knows the gateway); `install` and `serving`
  never import each other; `server.services` never imports `server.api`, `server.bootstrap` or
  `cli`. `inference/serving/routing/` is pure: wherever the statement sits, it imports only the
  stdlib, `core`, `client` and itself, so the router tests on its own (L13).
  `server.api` reaches `inference.*` only through services (annotations aside). `fastapi` and
  `starlette` live only in `server.api`/`server.bootstrap`, `uvicorn` only in
  `server.bootstrap`, `httpx` only in `inference.serving`, `inference.agents`,
  `inference.install.fetch` and the `/v1` stream relay. Only `ModelManager` (and the agents'
  own unit, and the agent process's composition root, `commands/node/agent.py`) names
  `LocalAgent`: which agent the coordinator talks to is decided in one place, any other given to
  it as a factory (L12). The agent protocol's two sides, `inference/agents/coordinator/` and
  `inference/agents/host/`, never import each other, wherever the statement sits: they meet only
  on the wire (L14). The gateway's side of the route table and of the quotas
  (`inference/serving/routing/`, `inference/serving/quota/`, `server/services/inference.py`,
  `server/api/routes/openai/`; since 0.18 also a gateway worker's whole side:
  `inference/serving/gateway/`, `server/services/gateway/resolver.py`,
  `server/api/gateway_worker.py` and its composition root, `commands/node/gateway.py`) never
  imports the coordinator (`inference.serving.model_manager`, `.publisher`, `.scheduling`,
  `.ledger`, `.kv_feed`, `.broker`), the agents, nor
  the `inference.serving` package root that re-exports them, wherever the statement sits: it
  reads routes only through a `RouteTableSource`, leases quotas only through a `QuotaSource`
  and asks for admission only over `omnia.gateway.v1` (L15). The supervisor's side of central
  admission (`inference/serving/broker.py`, `server/services/gateway/channel.py`) is the
  coordinator's. `inference/serving/replicas/pool.py` is the one module on both sides: a single
  process (`[gateway] workers = 1`) still admits and sends in it. The
  gateway's quota side (`inference/serving/quota/`) is pure like the router: wherever the
  statement sits, it imports only the stdlib, `core`, `client` and itself; and fair admission
  (`inference/serving/replicas/fairness.py`) only the stdlib (L16).
- **Concurrency** (`test_concurrency.py`, C1). The API, the services, serving, the agents, the
  gateway's bootstrap (`server/bootstrap/gateway/`) and a gateway worker's root import no
  thread or process pool (`threading`, `concurrent`, `multiprocessing`), with one allow-listed
  exception, named with its reason in the check: `inference/serving/prompts/pool.py`, the
  tokenizer lanes (0.19): see [Concurrency](#concurrency).
- **Workers** (`test_workers.py`). `workers/` runs inside an engine's own venv, which holds a
  copy of exactly `__init__.py`, `core/__init__.py`, `core/multipart_form.py`, `workers/` and
  `client/`: so a worker imports from `omnia_infer` only `omnia_infer.workers.*`,
  `omnia_infer.core.multipart_form` and `omnia_infer.client` (anywhere in the file), otherwise
  only the stdlib and its own engine's packages, and never fastapi, uvicorn or httpx.
  Nothing outside `workers/` imports it. Every `-m omnia_infer.workers.<kind>` an engine
  launches is a package with a `__main__.py`.
- **Client** (`test_client.py`). `__init__.py` and `client/` import only the stdlib and
  `omnia_infer.client`, wherever the statement sits: never a third party, never the gateway. A
  copy of just those files imports every client module under `python -I -S`.
- **Tests mirror the source tree** (`test_tests_mirror_src.py`):
  `src/omnia_infer/core/process/output.py` is tested in `tests/core/process/test_output.py`
  (`test_<module>[_<aspect>].py`).

Beyond what the checks can see: **one primary class per module** for real classes over about 40
lines; **classes own their data and behaviour**, and a class that has grown a second
responsibility is split into collaborators, which are passed in; **extend through registries,
not switches**: an engine (`@register_engine`), a device probe (`@register_device_probe`), a
router filter, scorer or picker (`@register_filter`, `@register_scorer`, `@register_picker`), a
subcommand (`server/bootstrap/commands/COMMANDS`).

What never moves without a release note (and, since 1.0, only additively: see
[Compatibility promise](#compatibility-promise)): the commands and their flags, JSON lines and exit
codes; the HTTP routes, scopes, bodies and error codes; config keys (`[tenants]` and its
`[tenants."<name>"]` keys among them, `[engines.vllm] kv_events`, `kv_cpu_gib` and
`local_tokenizer`, `[routing] overlap_credit`, `[gateway] workers`); the `[kv]` extra's name;
`agent --drain-seconds`, the gateway worker's exit 4 and `POST /admin/gateway/recycle` (1.0); environment variables (`OMNIA_INFER_GATEWAY_SECRET`, `OMNIA_INFER_GATEWAY_COMMAND`
among them); `serve --workers` and the `gateway` command with its `PROCESS.md`; the
`omnia_infer.cli:main` entry point (and `python -m omnia_infer`); the agent protocol and the
agent process contract (`contracts/`, below); the client's module paths
(`omnia_infer.client.*`) and the files Omnia vendors; the location of the engine
locks inside the package (`inference/engines/locks/`); and the worker packages the engines
start (`omnia_infer.workers.stt`, `.tts`, `.embeddings`, `.image`, `.ocr`, `.vad`). An engine env prepared by
an older version is re-pointed at the current worker package when `serve` starts.

## Dependencies

`deploy/deps/manifest.toml` is the one place a pin lives (architecture D39): every file taken
from outside is a URL, a size and a sha256, or a lock compiled from pinned roots, and each row
says what uses it. The installed gateway never reads it: modules and the Rust toolchain file are
generated from it, and each lock is compiled from its row.

| Table | One row is | Generated into |
|---|---|---|
| `[[tool]]` | a build-time toolchain and its version (`uv`, `rust`, `maturin`; CI reads them with `deps show`) | `native/rust/kv-keys/rust-toolchain.toml` (`rust`) |
| `[[python]]` | one python-build-standalone archive (minor version x target triple) | `inference/engines/pins.py` |
| `[[lock]]` | one engine x target's pip roots (a root may be a wheel's URL, `name @ https://...`, pinned in the lock by that URL), Python, index, `no_emit`, `overrides` (requirements that replace what the roots' metadata asks for: `uv pip compile --override`), `macos_target` (the oldest macOS its wheels may need, `MACOSX_DEPLOYMENT_TARGET`), `exclude_newer`, and its lock file's `lock_sha256`; `generated = false` for a hand-written lock (its sha256 checked only) | `inference/engines/locks/<engine>/<os>-<arch>-<accelerator>.txt`, by `scripts/deps/lock_engines.py` |
| `[[binary]]` | an upstream archive (`member`: the binary inside it) | `inference/engines/pins.py` |
| `[[wheel]]` | an upstream wheel used as an archive (`origin = "upstream"`: cuBLAS), or one of ours (`origin = "ours"`, with `source`, `install_into`, `enabled` and `tested_with`: below, "Kernels and extensions"); `install_into` names engines (`engine:mlx`) or one of omnia-infer's extras (`extra:kv`: a compiled wheel of ours on PyPI at its `url`, which the extra must admit) | `inference/engines/pins.py` (ours as `EXTENSIONS`, by engine, enabled ones only); a `tested_with` also `<source>/src/<import package>/patch/tested.py` |
| `[[artifact]]`, `[[source]]` | a binary we build; a source tarball fetched at build time | `inference/engines/pins.py` (`ARTIFACTS`, `SOURCES`; the gateway worker's as `GATEWAY_WORKER`) |
| `[[bundle]]` | one platform's release kit, `omnia-infer-<version>-<os>-<arch>.zip`: its `url`, `version` and `platform`, no sha256 (it holds the wheel the pins are generated into); an `[[artifact]]` or one of our `[[wheel]]`s ships in it when it names it in `bundle`, with its `path` inside (and then no `url`) | `inference/engines/pins.py` (`BUNDLES`; each member as a `BundleMember`) |
| `[[weights]]` | one catalog variant's files, `<model id>/<format>`: a Hugging Face `repo` at a `revision` (each file's `path`, written under `folder`), or a `url` per file | `inference/catalog/entries/weights.py` (Kokoro's two rows also `workers/tts/pins.py`, MiniLM's `workers/embeddings/pins.py`) |

`used_by` names what a row reaches: `engine:<registry name>`, `model:<catalog id>`,
`module:<dotted path>`, `test:<repository path>` or `ci:<workflow job>`. An engine implies its
module, that module's mirrored tests and every catalog model one of whose variants names it; a
model implies `tests/inference/catalog/`; every row implies the module it is generated into; and
a module implies the mirrored tests of every package module that imports it (its real consumers).
A change to `tool:uv` re-checks every lock in the `Deps locks` workflow.
Platforms are `<os>-<arch>[-<accelerator>]` (no accelerator: the CPU).

**Bump a pin:** edit its row (a lock row for a new target also needs the target in
`scripts/deps/lock_engines.py`'s table of uv platforms). For a lock, set `exclude_newer` to now and
run `python -m scripts.deps.lock_engines <engine>` with the manifest's uv
(`omnia-infer deps show tool:uv --field version`). Then `omnia-infer deps generate` refreshes
`lock_sha256` and the generated modules, and `omnia-infer deps check` must pass (CI runs it).
`omnia-infer deps impact <name>` says what the bump reaches; a PR that changes only the manifest
and its generated files runs just those tests, plus `tests/architecture` and `tests/contracts`,
and `deps-locks.yml` regenerates its locks with network. A deliberate change to the catalog or
an install plan also updates `tests/inference/catalog/catalog_golden.json`
(`OMNIA_INFER_UPDATE_GOLDEN=1`). Never edit a generated file or a lock by hand:
`tests/architecture/test_pins_are_generated.py` and `test_every_lock_is_in_the_manifest.py` fail
with the command to run.

## Kernels and extensions

Architecture §6.12 and D41. `extensions/kernels/` is the op library, built as the pure-Python wheel
`omnia-kernels`; `extensions/<engine>/` are packages installed into that engine's own venv
(`omnia-ext-mlx`; `omnia-ext-vllm` is a skeleton, never installed yet). Both are real code:
never a `.patch` file (`tests/architecture/test_no_patch_files.py`), a submodule or a vendored
tree. Sources and tests stay apart, the tests mirroring the sources:

```
extensions/kernels/
  src/omnia_kernels/  core/ (registry, dispatch, impl, extension, extension_registry),
                      include/metal/, ops/<op>/
  tests/              core/, ops/<op>/
  bench/ops/<op>/     bench_<op>.py; bench/ops/bench_fused.py (the fused decode ops, chained)
extensions/<engine>/
  src/omnia_ext_<engine>/
    __init__.py       the entry point only (mlx: the launcher; vLLM: register())
    runtime/          the launcher or registrar, the loader patch, the registry, the engine-side
                      Extension base
    system/           host checks
    patch/            version-guarded patches and their guard (tested.py, generated)
    ops/<op>/         one kernels op bound to this engine
    models/<family>/  one model family's wiring of ops
  tests/              runtime/, system/, patch/, ops/<op>/, models/<family>/
  bench/models/<family>/  end-to-end A/Bs on a real checkpoint (bench_qwen3_decode.py)
```

**An op** is a folder `extensions/kernels/src/omnia_kernels/ops/<op>/`:

| File | Holds |
|---|---|
| `op.toml` | `[op]`: `name` (the folder's), `dims` (the shape it is selected on), `params`, `dtypes`; one `[[impl]]` per implementation: `name`, `backend` (`metal`, `cuda`, `hip`, `cpu`), `archs` (`apple-m1+` is that generation and later), `dtypes`, `priority`, `entry` (`impls.<backend>.impl:<Class>`), `experimental`, and `[impl.constraints]` per dim or parameter (an int, a list, or `{min, max, multiple_of}`) |
| `spec.py` | the cases (shapes from a real model's `config.json`), input generators, the tolerance per dtype, and the bytes and FLOPs a case moves |
| `reference.py` | the op in numpy: what every implementation is checked against |
| `impls/base.py` | the op's abstract base (a `KernelImpl`: `warmup(dtype, shape, params)` and the op's own `__call__`) |
| `impls/<backend>/` | one implementation each, a subclass of that base (the registry refuses anything else); only backends with an implementation have a folder |

Its tests are `extensions/kernels/tests/ops/<op>/`, its microbenchmark
`extensions/kernels/bench/ops/<op>/`. Metal implementations build on `core/metal.py`
(`MetalSource`: a body and its `include/metal/` headers, one kernel per set of constants). An op
may declare two on one backend, as the fused decode ops do: `metal_exact` reproduces MLX's own
summation order (`include/metal/mlx_exact.h`), so its result equals the stock ops bit for bit,
and `metal_v1` reads each row split across a threadgroup (`include/metal/splitk.h`, sized per
shape by `SplitkSizing`), faster and equal to the dtype's rounding; the higher priority is the
default, a model's options pick the other.
`OpRegistry` reads every `op.toml` strictly: an unknown key, backend, dtype, constraint or name
is an error at start-up. `Dispatcher.select(op, dtype, shape, params)` takes the
highest-priority implementation whose backend, architecture, dtype and constraints hold, caches
it per key, and logs once why each other one was rejected; `kernel(...)` builds and warms it up,
and an implementation that fails to build is rejected with its error (the engine's stock path
runs). Authority, highest first: the model's choice, then the declarations. There is no global
switch: a kernel is an optimisation for particular models' ops.

**Optimisations and per-model options.** An optimisation is an `Extension`
(`omnia_kernels.core.extension`) with an `id` and the `ops` it runs: an op bound to one engine
(`ops/qmv4/`, id `qmv4`) or a model family's wiring (`models/qwen3/`: id `qwen3.fused_decode`,
the fused decode ops on every decoder layer, or `qwen3.qmv4_mlp`, qmv4 on the MLP only). An op
that only a family's wiring calls (the fused ones: `qkv4`, `qkrope`, `qmvadd4`, `qmlp4`) has a
binding in `ops/<op>/` that is no optimisation of its own: the wiring's optimisation lists it in
its `ops`. Each registers itself into its engine's `ExtensionRegistry`
(`runtime/registry.py`), which discovers every subpackage of `ops/` and `models/`: adding one is
a new subpackage and its tests, never an edit to a central list. A catalog variant lists the
ops it may run (`extensions = ("qmv4",)`) and names the optimisations it uses in
`additional_config`, each with its options, in the spirit of vLLM's `--additional-config`:
`{"qwen3.qmv4_mlp": {"impl": "metal_v1"}}`; an op no table names runs its own binding, and
`"impl": "reference"` keeps the engine's stock path (the A/B side of an end-to-end run).
`apply(ctx, additional_config)` reads only its own table: one optimisation serves every model
that names it, each with its own options, and a model may name several. An unknown id, an id
running an op the model does not list, an unknown key in a table, or an implementation nobody
declares is warned about at the engine's start and ignored (the reference runs for the last);
an op with no plug point stops the start. `tests/inference/catalog/test_models.py` checks each
variant's ops and tables.

**Adding an op:** its folder as above; `pytest extensions/kernels` (the CPU implementation runs
everywhere, Metal ones where a device is) and the three benchmark levels before it is on by
default: correctness against the reference for every implementation, dtype and case; the
microbenchmark (`python extensions/kernels/bench/ops/<op>/bench_<op>.py`: interleaved with the
engine's own op, JSON out, not slower on any shape beyond two of the baseline's standard
deviations); and end to end (`omnia-infer bench`, the model with `"impl": "reference"` and without,
interleaved runs). Then its binding in each engine
(`extensions/<engine>/src/omnia_ext_<engine>/ops/<op>/`), and the catalog variant's `extensions`
and `additional_config`.

**How an extension is installed and switched on:** its `[[wheel]]` row (`origin = "ours"`,
`source`, `install_into = ["engine:<name>"]`, `platforms`, and the kit it ships in: `bundle` and
`path`) puts it in that engine's install plan, after the lock (`--no-deps --require-hashes`;
"runtime add-ons" in the plan): `prepare` takes it from its platform's release kit, fetched once
per version into `<home>/bin/native/<version>/`, and verifies it by its pinned size and sha256. An
env that holds the mlx extension launches through `python -m omnia_ext_mlx --served-model-name <id>
[--ops ...] [--additional-config <json>] -- <mlx_lm.server arguments>` (the argv, D14); on a
machine that fails its checks (no Metal, an mlx or mlx-lm outside its row's `tested_with`) it
serves stock. Our wheels build reproducibly (`python -m scripts.build.wheels`: hatchling pinned, a
fixed `SOURCE_DATE_EPOCH`), so a change to `extensions/*/src` changes their sha256: run `python -m
scripts.build.wheels --write` and `omnia-infer deps generate`, and point the row's `bundle` at the
release that will ship the new bytes (`release.yml` rebuilds them at the tag and refuses a mismatch
before it builds the kits). Until then, `OMNIA_INFER_ARTIFACTS_DIR=<folder of built wheels>` makes
`prepare` take them from there (by file name, with the pinned sha256 only). A lock bump of a
package in a `tested_with` fails `deps check` until the extension's tests have run with it and the
row says so. In CI's `Native` job (above), `extensions/kernels/ci.toml` runs `pytest
extensions/kernels` (Ubuntu, and macOS with the mlx lock) and rebuilds the wheels;
`extensions/mlx/ci.toml` (macOS, the mlx lock) and `extensions/vllm/ci.toml` (Ubuntu) run the
extensions' tests.

## Concurrency

The policy is architecture §6.13's; in short:

- **One asyncio loop per process on the hot path, and no threads there.** Every step of a
  request (parse, auth, route, admit, relay) is bounded synchronous work between awaits. The
  same holds for the control loops: the coordinator's directory and fleet, an agent's runtime.
- **Threads only for blocking native or OS calls, off the hot path:** a device probe
  (`nvidia-smi`), file I/O, a weight file's sha256, through `asyncio.to_thread`. A thread never
  runs CPU-bound Python.
- **CPU-bound Python goes to processes** (a worker's own, an installer's; and since 0.19 the
  routing process's tokenizer lanes: rendering a chat template is CPU-bound Python, so it runs
  in `spawn` processes that dial the routing process back on loopback, never in a thread).
- More cores mean more processes, never more threads; free-threaded Python is watched, not
  relied on.

C1 checks the first two where a check can: no thread or process pool is imported on the hot
path, in the control loops, or in `bench` (a load generator). Workers (their own processes) and
the metric registry's lock (for a value recorded from a thread) are outside it, and so is the
one exception it names: `inference/serving/prompts/pool.py` (§6.13 rule 3, D31), which starts
the tokenizer lanes' processes (`multiprocessing`, imported at the first lane only).

## Contracts

A seam between processes is a schema plus conformance vectors (architecture D10, D16), at the
repository root:

- `contracts/omnia/agent/v1/agent.proto` is the agent protocol v1, the source of truth;
  `agent.descriptor.json` beside it is its descriptor set (`buf build contracts --path
  contracts/omnia/agent/v1/agent.proto --exclude-source-info --as-file-descriptor-set -o
  contracts/omnia/agent/v1/agent.descriptor.json`), and `PROCESS.md` the agent process's
  contract (argv, env, exit codes, signals). `buf` is a CI tool only: `buf lint`, `buf
  breaking` (`WIRE_JSON`) and "the descriptor is up to date" run there.
- The Python side mirrors it by hand: frozen dataclasses (`inference/agents/protocol.py`, and
  the messages they hold) written by `ProtoJson` as proto3 JSON. `tests/contracts/` checks them
  against the descriptor (names, types, cardinality, presence, enums, oneofs, zero defaults),
  the golden encodings, and the tolerant, invalid and scenario vectors in
  `contracts/conformance/agent/v1/`. A wire change regenerates the goldens
  (`OMNIA_INFER_UPDATE_GOLDEN=1`) and shows in their diff.
- **The swap test** (`tests/contracts/test_agent_swap.py`) runs the agent-side suite against an
  agent executable: `OMNIA_INFER_AGENT_COMMAND` (a JSON argv prefix, e.g.
  `["/path/to/agent"]`; hidden, test only, never in the user guides) replaces
  `python -m omnia_infer` wherever `serve` or a test starts an agent. Any implementation must
  pass it, as the Python one does on every CI leg; `omnia-infer fake-engine` gives it engines
  with no model behind them.

- `contracts/omnia/routing/v1/routing.proto` is the route table (D20): its messages and its
  `Watch` long-poll, mirrored by `inference/serving/routing/table/` and written by the same
  `ProtoJson` (`core/wire.py`), with its own descriptor set, built the same way: `buf build
  contracts --path contracts/omnia/routing/v1/routing.proto --exclude-source-info
  --as-file-descriptor-set -o contracts/omnia/routing/v1/routing.descriptor.json`.
  `contracts/conformance/routing/v1/` adds `requests/` (what a request reads as) and
  `decisions/` (which replica each request goes to, and why): routing decisions are a contract
  (D21), replayed bit for bit. Its swap test (`tests/contracts/test_routing_swap.py`) runs a
  reader in its own process: `OMNIA_INFER_ROUTE_READER_COMMAND` (a JSON argv prefix; hidden,
  test only) replaces `python -m tests.fakes.route_reader`.
- `contracts/omnia/quota/v1/quota.proto` is the quota leases (D24): a gateway's `Lease` of its
  tenants' allowances from the coordinator's ledger, mirrored by `inference/serving/quota/terms.py`
  and written by the same `ProtoJson`, with its own descriptor set, built the same way: `buf
  build contracts --path contracts/omnia/quota/v1/quota.proto --exclude-source-info
  --as-file-descriptor-set -o contracts/omnia/quota/v1/quota.descriptor.json`.
  `contracts/conformance/quota/v1/` adds `scenarios/`: a ledger's settings, then lease calls and
  the exact replies, replayed on a fake clock. Its swap test (`tests/contracts/test_quota_swap.py`)
  runs two gateways in processes of their own on one ledger:
  `OMNIA_INFER_QUOTA_GATEWAY_COMMAND` (a JSON argv prefix; hidden, test only) replaces
  `python -m tests.fakes.quota_gateway`, the secret in `OMNIA_INFER_QUOTA_SECRET`.
- `contracts/conformance/engine/v1/gauges/` pins what an agent reads from an engine's own load
  figures, and `engine/v1/kv_events/` what it relays of an engine's KV event stream (one stream
  recorded live from vLLM 0.16).
- `contracts/omnia/kv/v1/kv.proto` is the KV events an agent relays (D25): omnia's block keys,
  never an engine's hashes, posted to `/omnia.kv.v1.KvEvents/Publish` on either control
  listener, with its own descriptor set, built the same way: `buf build contracts --path
  contracts/omnia/kv/v1/kv.proto --exclude-source-info --as-file-descriptor-set -o
  contracts/omnia/kv/v1/kv.descriptor.json`. `contracts/conformance/kv/v1/` adds `keys/` (a
  prompt's tokens to its keys), `render/` (what a request asks the engine's `/tokenize`),
  `tokenizer/` (recorded live; since 0.19 each names its tokenizer files by sha256, and
  `tests/contracts/test_kv_local_tokenizer.py` replays them through the routing process's own
  tokenizer where the files are found under the hidden `OMNIA_INFER_TOKENIZER_FILES`),
  `templates/` (0.19: public models' chat templates and generic `/tokenize` bodies rendered by
  vLLM's own code, `scripts/contracts/record_templates.py`; replayed in CI by the local renderer) and
  `streams/` (batches to what the index holds). The routing decision vectors gain
  `kv_room.jsonl` and `kv_prefix.jsonl`, and in 0.19 `kv_overlap.jsonl` and `kv_partial.jsonl`
  (a profile's `overlap_credit`, `routing.v1` field 6; a request's `prompt_tokens` beyond its
  blocks).

- `contracts/omnia/gateway/v1/gateway.proto` is the stream between a gateway worker and its
  supervisor (D30): one `Frame` per Connect envelope (a flag byte, a 4-byte big-endian length,
  at most 4 MiB, then the frame's proto3 JSON) on one loopback TCP connection per worker,
  written by the same `ProtoJson`, with its own descriptor set, built the same way: `buf build
  contracts --path contracts/omnia/gateway/v1/gateway.proto --exclude-source-info
  --as-file-descriptor-set -o contracts/omnia/gateway/v1/gateway.descriptor.json`.
  `PROCESS.md` beside it is the gateway worker process's contract (its command line, the shared
  socket, the hello, the order of a request's frames, drain and exit codes), so a worker in
  another language can replace `omnia-infer gateway`: when `OMNIA_INFER_GATEWAY_COMMAND` holds
  a JSON argv prefix, the supervisor starts its workers with it in place of its own
  `python -m omnia_infer` (the swap test does), the run's secret in
  `OMNIA_INFER_GATEWAY_SECRET`. `contracts/conformance/gateway/v1/` holds `messages/`,
  `tolerant/`, `invalid/`, `envelope/` (frames as bytes) and `scenarios/` (a request's frames,
  in order, recorded from the real supervisor; 0.19's `admit_with_prompt.jsonl`: `Admit.prompt`,
  a `PromptInput`, the request the supervisor keys itself); `tests/contracts/test_gateway_swap.py` runs a
  scripted worker against a real supervisor.

- 1.0 adds `agent.v1`'s `Snapshot.draining` (field 5, D37) and `routing.v1`'s
  `ROUTE_STATE_DRAINING` (3), each with vectors (`messages/Snapshot.draining.json`,
  `decisions/draining_replica.jsonl`), and `contracts/http/v1/` (the 1.0.0 HTTP baseline, D38).
- `contracts/reference/go-agent/` is the Go reference agent (CI only, below).

v1 changes only additively (new fields, new enum values, new oneof members); anything else is a
v2, served beside v1 at its own paths for a release.

## Compatibility promise

From 1.0.0 (architecture D38) these surfaces change only additively until a 2.0:

- the HTTP routes, their scopes, bodies and error codes (`contracts/http/v1/`: the 1.0.0
  OpenAPI document and the error codes with their statuses);
- metric names and labels (new families and new label values are allowed);
- the client (`omnia_infer.client`, and the files Omnia vendors);
- the CLI: its commands and flags, exit codes and JSON lines;
- config keys, and the public environment variables;
- the five v1 contracts (`agent`, `routing`, `kv`, `quota`, `gateway`) and both `PROCESS.md`
  files (the agent's and the gateway worker's);
- the existing conformance vectors (new ones may be added; an old one replays unchanged).

Not frozen: internal Python (module paths and classes behind the client), log text, metrics'
`HELP` text, the engine locks, and the on-disk state of a home (migrated forward at start, never
back).

**Versioning.** SemVer. A patch fixes; a minor adds; only a major removes or changes. A node
agent must share its coordinator's `major.minor` (patches may differ either way), so nodes are
upgraded one at a time within a minor and together across one; a gateway worker must be its
supervisor's exact version (they ship as one install).

**Deprecations.** Announced in a minor's `### Deprecated` section of the CHANGELOG, warned about
at use (one log line, or a response header for an HTTP route), and removed only in the next
major.

## Conformance as the contract

The suites below are the compatibility contract: any implementation of a seam must pass them,
as the Python one does on every CI leg. The vectors under `contracts/conformance/` are
normative; the test modules are how to replay them.

| Seam | Suite | Against another implementation |
|---|---|---|
| Agent (`agent.v1` + `PROCESS.md`) | `tests/contracts/test_agent_swap.py`, `test_agent_swap_node.py` (vectors: `contracts/conformance/agent/v1/`) | `OMNIA_INFER_AGENT_COMMAND='["/path/to/agent"]'` |
| Route table (`routing.v1`) | `tests/contracts/test_routing_swap.py`, `test_routing_vectors.py` (`requests/`, `decisions/`) | `OMNIA_INFER_ROUTE_READER_COMMAND` |
| Quota leases (`quota.v1`) | `tests/contracts/test_quota_swap.py` (`scenarios/`) | `OMNIA_INFER_QUOTA_GATEWAY_COMMAND` |
| Gateway worker (`gateway.v1` + `PROCESS.md`) | `tests/contracts/test_gateway_swap.py` (`messages/`, `envelope/`, `scenarios/`) | `OMNIA_INFER_GATEWAY_COMMAND` |
| Gateway worker, as a client sees it (1.1) | `tests/contracts/test_gateway_http_swap.py` (`gateway/v1/http/`, recorded with `scripts/contracts/record_gateway_http.py`), `test_gateway_metrics_parity.py`, and the cluster, identity and chaos suites in `tests/server/bootstrap/gateway/` | `OMNIA_INFER_GATEWAY_COMMAND` |
| KV events (`kv.v1`) | the `kv/v1` vector tests (`keys/`, `streams/`, `render/`, `templates/`, `tokenizer/`) | replay the JSON vectors |
| HTTP | `tests/contracts/test_http_compat.py` (`contracts/http/v1/`) | compare a server's `/openapi.json` with the baseline |

Each variable is a JSON argv prefix, read by the tests only (never by a user's server), and
never named in the user guides.

**The Go reference agent** (`contracts/reference/go-agent/`, its README) is a second agent
written from `agent.proto` and `PROCESS.md` alone, in Go's standard library. CI's `Contracts`
job vets it, builds it at this version and runs both agent swap suites against it; it gates the
merge. It is never shipped. A change to the agent contract that it cannot follow is a change
the contract did not say enough about: fix the contract (or the Go agent), in the same PR.

**The Go gateway worker** (`native/go/gateway-worker`, 1.1, D44) is shipped, unlike the reference
agent: `[gateway] worker = "go"` runs it. Its module in CI's `Native` job (Linux, macOS and
Windows; `native/go/gateway-worker/ci.toml`) runs `gofmt`, `go vet` and its Go tests (every
gateway.v1 vector and the routing.v1 `requests/` vectors), builds it at this version with the
manifest's `[[tool]] go`, and runs the gateway swap suite, the HTTP transcripts, metrics parity and
the cluster, identity and chaos suites against it; the Linux leg rebuilds every pinned
`[[artifact]]` and checks its sha256 (`scripts/build/gateway_worker.py --check`). A change to what
the Python worker answers changes the HTTP vectors: re-record them (`python
scripts/contracts/record_gateway_http.py`), review the diff, and make the Go worker answer the same in the
same PR. Bumping the Go toolchain or changing the worker's code changes its binaries: `python
scripts/build/gateway_worker.py --print <version>` gives the rows' new sizes and sha256s. On the
Python side the gateway knows a worker only as a `GatewayWorker`
(`server/bootstrap/gateway_workers/`): another implementation is one subclass (its
executable, and `prepare` if it must be fetched) plus one branch in `GatewayWorkerSelector`.

## Releasing

1. The version in `src/omnia_infer/__init__.py`; `omnia-infer openapi > docs/openapi.json`.
2. The CHANGELOG's section (Added, Changed, Deprecated, Fixed, Unchanged, Measured); for a
   minor, what it adds to the frozen surfaces.
3. `docs/architecture.md`: §7's row marked shipped with its departures, the new D-numbers (§9),
   the open questions answered or re-opened (§10).
4. Contracts: `buf lint`, `buf breaking` against the base and the newest `v1.*` tag, the
   descriptor sets rebuilt (`buf build ...`, below), every changed golden reviewed in the diff.
5. HTTP: `tests/contracts/test_http_compat.py` green; a major alone may replace
   `contracts/http/v1/` (a 2.0 starts `contracts/http/v2/`): CI fails a PR whose
   `contracts/http/v1/` differs from the newest `v1.*` tag's.
6. The single-process identity golden (`test_single_identity.py`) unchanged unless a visible
   change says so, and the N = 1 overhead bound (§6.13) met.
7. The live check when serving or routing changed (the release plan says which rows).
8. The privacy check: the diff, the PR body and the release notes hold no host, address, path
   or name.
9. The release kits: one `[[bundle]]` row per platform at the new version, and every bundled
   `[[artifact]]` and `[[wheel]]` naming its kit (`python -m scripts.build.gateway_worker --print
   <version>` writes the worker's rows); `python -m scripts.ci.native bundles --version <version>
   --out dist` builds them locally as the release will.
10. Tag (`vX.Y.Z`), deploy, bump Omnia's pin, and update `archive/infer-progress.md` (the
    maintainer's). `release.yml` then builds the kits, `omnia-infer-<version>-<os>-<arch>.zip`
    (omnia-infer's wheel, that platform's native files, a `bundle.json`), refusing a member that is
    not its row's, and attaches them with `SHA256SUMS`: the release's only assets beside GitHub's
    source archive.

A module with a version of its own releases on its own tag, `<tag>-v<version>` (`kv-keys-v0.1.0`
for `native/rust/kv-keys`, its `[release.pypi] tag`): `release.yml` builds its wheels (one per
target) and sdist with maturin and publishes them to PyPI by trusted publishing (the `pypi`
environment of `release.yml`; PyPI's trusted publisher names that file), printing each file's
sha256 for its `[[wheel]]` rows. No module needs a workflow of its own.
