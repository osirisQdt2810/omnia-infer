# Contributing

## Running the checks

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]" ruff
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

The tests need no GPU and no model: engines run against fake probes and fake processes, and the
Windows-only tests run real processes on the Windows CI leg.

## Code layout

The package is a tree of small packages, each named after one responsibility. A package's
`__init__.py` says what it is for, lists its modules, and re-exports its public names; callers
import from the package, not from its internal modules.

Two distributions share this repository (`client/` holds the second): `omnia_infer_client` is
the stdlib-only wire contract (dataclasses, a `Codec`, `InferClient`/`AdminClient`); everything
below is the gateway, built on it.

```
src/omnia_infer/
├── cli/                  the omnia-infer command
│   ├── command_line.py   CommandLine: the parser built from the commands; main()
│   ├── config_source.py  ConfigSource: a hand-written config for `token`'s own -c/paths
│   ├── failure.py        Failure: an error on stderr and as a JSON line, with its code
│   ├── json_error_parser.py
│   └── commands/         one Command class per subcommand (serve, token, devices)
├── config/               a hand-written TOML config: AppConfig, SectionReader, HomeResolver
│   └── sections/         one value object per table: server, paths, devices, models, managed
├── devices/              Device, DeviceProbe, Support, the probe registry, MachineProbe/Report
│   └── machine/          this machine: Host and its C runtime, display adapters, CPU load
├── platforms/            one package per hardware platform, each registering its DeviceProbe
├── environment/          Platform, MemoryModel, EnvCheck: what a build is checked against
├── engines/              the stateless Engine ABC, EngineSupport, WorkerLaunch, PlatformBuild
│   └── text/, stt/, tts/, embeddings/, image/   one package per kind, each with its own
│                                                 engines and checked-in pip locks (locks/)
├── catalog/              ModelSpec, ModelVariant, ModelCatalog, PinnedAsset
│   ├── offer/            BackendResolver, AvailabilityResolver, ModelFilter, Recommender
│   └── entries/          the pinned text, speech, TTS, embedding and image models
├── install/              EngineInstaller, ModelInstaller (prepare/fetch kept apart, D7), DiskSpace
│   ├── env/              EngineEnv, EnvBuilder, PythonProvisioner, WorkerPackage, LockSelector
│   ├── fetch/             PinnedFetch, Archive, JsonLines, FetchProgress
│   └── binaries/         LlamaCppBuilds, CudaLibsPins, PythonBuilds, LlamaServerCheck
├── serving/              Worker, WorkerPool, ModelManager, RequestQueue, Placement, IdleReaper
│   └── process/          LoopbackPort, RunLog, FailureOutput, LibraryPath, WorkerLauncher
│       └── trees/        a model's processes as one tree: POSIX group, Windows job object
├── home/                 HomeLayout, HomeLock (one gateway per home), SelectionStore
├── auth/                 TokenStore (named, scoped tokens), TokenHolder, Lockout, LegacyKey
├── services/             InferFailure, the one error model every route raises through
│   ├── admin/            Machine/ModelLibrary/Engine/Selection/Settings/ControlService
│   ├── inference/        InferenceService, ModelResolver, VoiceDirectory
│   └── jobs/             Job, JobBoard, JobRunner, and the steps a mutation runs as a job
├── api/                  ApiApp (the FastAPI app), ApiDependencies, ErrorHandlers, StreamRelay
│   ├── admin/            one router per admin resource (machine, models, engines, selection, …)
│   ├── openai/           one router per OpenAI-style resource (chat, embeddings, audio, …)
│   └── security/         AccessGuard (the one middleware), ScopePolicy, ClientAddress
├── bootstrap/            Container (wires a home into every service), ServerRunner, StdinWatch
├── forms/                MultipartForm, CappedBody: reading a request's body
├── workers/              the engines' own server processes, started by module path
│   ├── common/           WorkerServer, WorkerArgs, AudioEncoder, PinnedFiles: shared by every kind
│   └── stt/, tts/, embeddings/, image/   one worker per kind
├── presets/              the packaged presets a managed home starts from
└── registry.py           Registry: the one name → class mechanism engines and probes use
```

The rules, checked by `tests/architecture/`:

- **A package holds at most seven modules of its own.** Split it into subpackages named after a
  responsibility before adding an eighth. Never `utils/`, `helpers/` or `misc/`.
- **One primary class per module**, named after it (`loopback_port.py` holds `LoopbackPort`). An
  exception or a small value object may sit beside the class that uses it.
- **Classes own their data and behaviour.** A class that has grown a second responsibility is
  split into collaborators, which are passed in (`ModelLibraryService` composes an
  `AvailabilityResolver`, an `EngineInstaller` and a `JobBoard`, not what each of those does).
- **Extend through registries, not switches**: an engine (`@register_engine`), a device probe
  (`@register_device_probe`), a subcommand (`cli/commands/COMMANDS`).
- **One dependency direction** (`tests/architecture/test_layers.py`): `cli` → `bootstrap` →
  `api` → `services` → `{serving, install, catalog, home, auth}` → `{platforms, engines}` →
  the foundation (`config`, `environment`, `devices`, `forms`). `engines/` never imports
  anything built on it; `workers/` imports only stdlib, `forms`, and its own kind.
- **Tests mirror the source tree**: `src/omnia_infer/serving/process/run_log.py` is tested in
  `tests/serving/process/test_run_log.py`.

What never moves without a release note: the commands and their flags, JSON lines and exit
codes; the HTTP routes, scopes, bodies and error codes; config keys; environment variables; the
`omnia_infer.cli:main` entry point (and `python -m omnia_infer`, `python -m omnia_llm`); and the
worker module paths the engines start (`omnia_infer.workers.stt.whisper_main`,
`.workers.tts.tts_main`, `.workers.embeddings.embeddings_main`, `.workers.image.image_main`).
