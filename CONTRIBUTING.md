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

```
src/omnia_infer/
├── cli/                  the omnia-infer command
│   ├── command_line.py   CommandLine: the parser built from the commands; main()
│   ├── config_source.py  ConfigSource: the config from -c, the environment, or the home
│   ├── failure.py        Failure: an error on stderr and as a JSON line, with its code
│   ├── json_error_parser.py
│   └── commands/         one Command class per subcommand (serve, token, devices, models)
│       └── managed/      init, engines, capabilities, and FetchReport for their downloads
├── config/               the TOML config: AppConfig, SectionReader, HomeResolver
│   └── sections/         one value object per table: server, paths, devices, models, managed
├── devices/              Device, DeviceProbe, Support, the probe registry
│   └── machine/          this machine: Host and its C runtime, display adapters, CPU load
├── platforms/            one package per hardware platform: its probe (and MLX on Apple)
├── engines/              Engine, EngineOptions, the engine registry
│   ├── process/          ProcessEngine, LoopbackPort, RunLog, FailureOutput, LibraryPath
│   │   └── trees/        a model's processes as one tree: POSIX group, Windows job object
│   └── backends/         vllm, diffusers, llamacpp, faster_whisper
├── managed/              a managed install: ManagedHome, Capabilities (the report), SelectionReport
│   ├── modes/            ModeSupport (does a mode run here, on what), HostMemory
│   ├── llama_server/     which llama-server runs each backend, and whether it can
│   ├── init/             ManagedInit: the home's config.toml; Selection (a mode per model); TomlWriter
│   ├── pins/             what may be downloaded: llama.cpp builds, CUDA libraries
│   │   └── models/       ModelPin, ModelCatalog, the pinned text and speech models
│   └── fetching/         Installer, PinnedFetch, Archive, DiskSpace, JsonLines
├── server/               the gateway: GatewayApp/create_app, RuntimeSettings, ErrorResponse
│   ├── access/           AccessGuard (the one middleware), TokenStore, Lockout, LegacyKey
│   ├── routes/           one router class per area: status, capabilities, setup, control
│   │   └── v1/           OpenAIRoutes, V1Endpoints, RequestedModel, EngineProxy
│   ├── serving/          Gateway, ModelManager, Placement
│   └── setup/            SetupService with SetupRequest, SetupPlanner, SetupRunner, SetupJob
├── forms/                MultipartForm, CappedBody: reading a request's body
├── workers/              the engines' own server processes, started by module path
│   ├── speech/           WhisperWorker, TranscriptRows, PyAvCompat
│   └── images/           ImagePipeline
├── presets/              the packaged presets `omnia-infer init` starts from
└── registry.py           Registry: the one name → class mechanism engines and probes use
```

The rules, checked by `tests/architecture/`:

- **A package holds at most seven modules of its own.** Split it into subpackages named after a
  responsibility before adding an eighth. Never `utils/`, `helpers/` or `misc/`.
- **One primary class per module**, named after it (`loopback_port.py` holds `LoopbackPort`). An
  exception or a small value object may sit beside the class that uses it.
- **Classes own their data and behaviour.** A class that has grown a second responsibility is
  split into collaborators, which are passed in (`Capabilities` composes `ModeSupport` and
  `HostMemory`; `SetupService` composes `SetupRequest`, `SetupPlanner` and `SetupRunner`).
- **Extend through registries, not switches**: an engine (`@register_engine`), a device probe
  (`@register_device_probe`), a subcommand (`cli/commands/COMMANDS`), a `/v1` endpoint
  (`V1Endpoints`), a setup job's failure code (`setup/runner.py: FAILURES`).
- **Tests mirror the source tree**: `src/omnia_infer/engines/process/run_log.py` is tested in
  `tests/engines/process/test_run_log.py`.

What never moves without a release note: the commands and their flags, JSON lines and exit
codes; the HTTP routes, scopes, bodies and error codes; config keys; environment variables; the
`omnia_infer.cli:main` entry point (and `python -m omnia_infer`, `python -m omnia_llm`); and the
worker module paths the engines start (`omnia_infer.workers.titled`, `.whisper_server`,
`.diffusers_server`).
