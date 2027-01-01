# Contributing

## Running the checks

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,kv]" ruff
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

The `[kv]` extra (`tokenizers`, `jinja2`: the routing process's tokenizer, 0.19; and `omnia-infer-kv`,
the native KV keys, 1.1) is a server's only; the suite passes without it too (its tests are skipped), as
one CI leg proves. The tests need no GPU and no model: engines run against fake probes and fake
processes (`tests/fakes/` holds a fake engine server, run as a real process too, a fake node agent, a
fake cluster of real agent processes over fake GPUs, and a cluster of "machines": node agent processes
over TLS from a throwaway CA, `trustme`, a dev dependency only), and the Windows-only tests run real
processes on the Windows CI leg.

`native/rust/kv-keys` (1.1, D43) is the KV keys and index in Rust, the `omnia-infer-kv` wheel.
In that folder, with the toolchain its `rust-toolchain.toml` names (rendered from the
manifest): `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` (and again with
`--features python`) and `cargo test` (the `kv.v1` vectors, no Python needed); `maturin build
--release` builds the wheel. Installed, it runs every KV test (their `rust` cases, among them the
differential tests against the Python oracle). Without it those cases are skipped and the suite
runs on Python alone, as CI's `test` legs do; its `native/rust/kv-keys` module in CI's `Native`
job runs both on three OSes.

`native/rust/tinyasr` (D55) is TinyASR for the engine of that name, the `omnia-infer-tinyasr` wheel:
the same commands, with `cargo clippy --no-deps`. `upstream/` in it is not ours: never edit, format or
lint it; `upstream.toml` says how to move it to another commit.

**Native modules in CI.** Every native module (a Rust crate under `native/rust/`, a Go program under
`native/go/`, and `extensions/`, our code inside other engines) is run by one `Native (<os>)` job per OS
(ubuntu, macos, windows), which runs `python -m scripts.ci.native` (D39). Each module declares itself in
a `ci.toml` beside its sources: its `toolchain` (`rust`, `go` or `python`), the `os` list it runs on,
the `paths` outside its folder a change to which affects it, an optional `isolated = true` (a venv of
its own, for a Python module that must not share the job's), `[env]`, `[commands]` by stage (`setup`,
`format`, `lint`, `test`, `build`, `check`, in that order; a command is a bash string, or `{ run =
"...", os = ["ubuntu"] }`), and an optional `[release]` (what `release.yml` builds of it: `bundle`,
commands writing its files for the release kits, or `[release.pypi]`, maturin wheels for PyPI on
omnia-infer's tag or on a `tag` of its own; "Releasing", below). Commands run in the module's folder
with `$REPO`, `$MODULE`, `$OMNIA_CI_OUT` (a scratch folder of its own), `$OMNIA_CI_DIST` (release builds
only) and `$EXE` (`.exe` on Windows) set; `scripts/ci/native/descriptor.py` and
`scripts/ci/native/release/spec.py` have the schema. The Test plan selects the modules a PR affects (a
changed file in the module's folder or under its `paths`; every module for a change to `scripts/ci/`,
`pr-pipeline.yml` or `pyproject.toml`), the job sets up Rust or Go only when a selected module needs it,
runs each module in its own log group (its first failing command ends that module, not the run) and
writes a pass/fail row per module to the run's summary. **A new native module is a descriptor:** add its
`ci.toml` in a folder of its own (`native/<lang>/<module>/`), with no workflow edit; a new toolchain is
the one exception (a setup step in the job and a value the descriptor accepts). To run one module
locally: `python -m scripts.ci.native run --os macos --modules '["extensions"]'`.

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
- `OMNIA_INFER_OCR_READER` = `auto` (default) | `native` | `model`: whether an OCR engine that
  reads with what the system brings may run here (D51, `OcrEngine.native`). `auto`: it runs where
  there is one (Apple's Vision on macOS); `model`: never; `native` where there is none logs a line
  and reads with the model.
- `OMNIA_INFER_VAD_DETECTOR` = `auto` (default) | `silero`: retired in 1.8, accepted until 2.0. A
  detector is an engine now (`engines/vad/`), so a model's engine says which one listens.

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

**The tree is the way of a request**: one folder per station, in the words of the picture in
[docs/architecture.md, "The flow"](docs/architecture.md#the-flow).

```
src/omnia_infer/
├── bootstrap/     the commands (commands/, one folder each), and what each process is made of:
│                  container.py, app.py, shapes/ (one process, or several)
├── gateway/       the front door: who may ask, how much, the way there and back; never sees a
│   │              device or a process
│   ├── api/         openai/{language, audio, vision}/ a file per route · policy/ who gets in, how
│   │                an error is told · worker_app.py what a gateway worker serves itself
│   ├── pipeline/    one request: stages/ its steps · forwarding/ to the engine and back
│   ├── live/        live audio: streams/{transcript, activity}/
│   ├── quota/       a tenant's limits, checked at the door
│   ├── link/        a gateway worker's line to the coordinator
│   └── workers/     the gateway worker processes: python/ go/
├── coordinator/   what runs where: queues, devices, loading, unloading; never sees a /v1 request
│   ├── replicas/    the running copies of a model, and their waiting rooms
│   ├── placement/   which device a model goes to, and when it leaves
│   ├── models/      which models can serve here, and how a pool of one is made
│   ├── agents/      its line to the agents: sessions/ listener/
│   ├── gateways/    its line to the gateway workers
│   ├── quota/       the one book of every tenant's allowance
│   └── admin/       a folder per admin page: routes.py its addresses, service.py what they do;
│                    jobs/steps/ a folder per step of a job
├── agent/         one machine's hands: processes/ an engine's process · local/ in this process ·
│                  host/ as a process of its own · kv/ which prompts its engines have cached
├── router/        which copy of a model is the best one: filters/ scorers/ pickers/ memory/
│                  prompts/; sends nothing
├── library/       catalog/ which models exist, and which are offered here · install/ engines'
│                  environments and weights
├── engines/       what answers: text/ stt/ tts/ embeddings/ image/ ocr/ vad/, and in each
│   │                base.py            what an engine of the kind must say to the gateway's side
│   │                backends/<engine>/ one engine: all of it
│   │                worker/            the same for the side in an engine's environment: base.py
│   │                                   what a worker of the kind must do, api.py its routes
│   ├── worker/      what every process inside an engine's environment shares
│   └── builds/      what an engine needs on each kind of machine
├── core/          what all of them stand on: devices/ home/ process/ telemetry/ kv_keys/
│   └── contracts/   what the boxes say to each other: admission/ agent/ gateway/ routing/ quota/
│                    kv/ engine/
└── client/        the API contract and an HTTP client, stdlib only; Omnia vendors it
```

Beside them `cli.py` and `__main__.py` (the `omnia-infer` command) and `envs.py` (the environment
knobs; every folder may read them). Each folder's `__init__.py` says what it is for and lists what is
in it. Outside `src/omnia_infer/`:

```
extensions/        our code inside servers that others wrote: omnia_ext/{kernels, mlx}/ tests/ bench/
native/            go/gateway-worker/ (main.go, internal/{core, gateway, router}/: the same names as
                   above) and rust/{kv-keys, tinyasr}/; each a module of its own, never imported by
                   the package
contracts/         the schemas between processes, their vectors, the Go reference agent
scripts/           the repository's tools, by job: python -m scripts.<group>.<tool>
                   (build/ deps/ bench/ contracts/ ci/ server/)
deploy/            deps/manifest.toml: everything that is ever downloaded
tests/             the same tree as src/omnia_infer
```

**What Omnia vendors:** exactly `omnia_infer/__init__.py` plus `omnia_infer/client/`, copied into
the add-on, where Anki's interpreter has none of the gateway's dependencies. So those files import
only the stdlib and `omnia_infer.client`, and `__init__.py` holds `__version__` (its one place;
`pyproject.toml` reads it from there) and imports nothing.

**Two environments in one engine's folder.** `engines/<kind>/backends/<engine>/` has two halves.
`engine.py` and `options.py` are the gateway's: what the engine offers, how it is installed and
started. `worker/` runs in the engine's own environment, which has none of the gateway's packages.
Preparing an engine installs none of our code there: `WorkerPackage` copies the worker side of every
engine (and `extensions/omnia_ext`) once per version, and points the environment at the copy. So a
`worker/` folder imports only itself, the kind's and `engines/worker/`, its engine's `options.py`,
`client/`, `core/file_names.py`, `core/multipart_form.py`, and the packages in its engine's lock.

### The rules

`tests/architecture/` holds them; each check also proves, on a small made-up tree, that it finds a
planted violation. They have few exceptions, and each is written with its reason beside the rule.

| | Rule | Test |
|---|---|---|
| **L1** | An import goes down: `bootstrap` > `gateway`, `coordinator`, `agent` > `router`, `library` > `engines` > `core` > `client`. The three in the middle never import each other: they meet in `core/contracts/` | `test_layers.py` |
| **L2-L4** | A third-party library has its few places. What serves a model never installs one. No import is relative | `test_layers.py` |
| **H1-H4** | The first two levels are named in the test: a new box, or a new part of one, is a decision. An engine is a folder with an `engine.py`, found by its place; nothing of it lies outside, and it never imports another engine | `test_shape.py` |
| **I1-I4** | What comes in variants has one shape: `base.py` with the abstract class, one folder of variants, a folder for each, its class in the file named for its role (`Scorer` in `scorer.py`). A `base.py` names no variant | `test_implementations.py` |
| **W1-W7** | A `worker/` folder is an island (above), and every package it imports is in its engine's lock | `test_workers.py` |
| **C1-C3** | `client/` imports only the stdlib | `test_client.py` |
| **E1-E5** | The same shape and sizes for `extensions/` and `native/go/`; `omnia_ext` and `omnia_infer` never import each other | `test_outside_src.py` |
| **S1-S8** | At most 5 modules beside each other (`__init__.py` aside; folders have no limit), 7 folders deep, 600 lines a module. Every `__init__.py` has a docstring that lists what is there, but for folders whose members are found by their place | `test_package_size.py`, `test_module_length.py` |
| **N1-N6** | A name says what a thing is, once, and never repeats its path (no `jobs/warm_job.py`); no `utils`, `helpers`, `common`, `shared` | `test_naming.py` |
| **M1-M4** | A small module that one sibling alone uses is part of that sibling. A module with several public classes lists them in its docstring | `test_merging.py` |
| | No thread and no process pool on the way of a request ([Concurrency](#concurrency)) | `test_concurrency.py` |
| | `tests/<path>/test_<module>[_<aspect>].py` tests `src/omnia_infer/<path>/<module>.py` | `test_tests_mirror_src.py` |

**Where nothing varies there is no `base.py`.** The steps of a request, the pages of the admin address,
the parts of the home folder each do another job; an abstract class above them would say nothing. A step
is any class with the one method `Stage` describes.

Beyond what a check can see: **one primary class per module** for classes over about 40 lines; **classes
own their data and behaviour**, and one that has grown a second responsibility is split into
collaborators, which are passed in; **no `if` about a variant** outside its folder: declare a method on
the base, and let the variant answer.

### How to add ...

**A model of an engine we have.** Its files as a `[[weights]]` row in `deploy/deps/manifest.toml`, one
entry in `library/catalog/entries/<audio, language or vision>/<kind>.py`, `omnia-infer deps generate`,
and the recorded catalog (`OMNIA_INFER_UPDATE_GOLDEN=1 pytest
tests/library/catalog/test_catalog_golden.py`).

```python
ModelSpec(id="kokoro-82m-v2", kind=Kind.TTS, name="Kokoro 82M v2", licence="Apache-2.0", ...,
          variants=(ModelVariant("kokoro", (Mode.CPU,), assets=WEIGHTS["kokoro-82m-v2/model"], ...),))
```

**An engine of a kind we have.** One folder. This is all the code of one that speaks with macOS's own
voices:

```python
# engines/tts/backends/macos_say/engine.py
@register_engine("macos_say")
class MacosSayEngine(TextToSpeechEngine):
    label = "macOS voices"
    worker = "SaySynthesizer"
    builds = (PlatformBuild.locked(Mode.CPU, "macos_say", pattern=PlatformPattern("macos", "arm64")),)

# engines/tts/backends/macos_say/worker/synthesizer.py
class SaySynthesizer(Synthesizer):
    sample_rate = 22050

    def load(self) -> None:
        self.speak("ready", "", speed=1.0)

    def speak(self, text: str, voice: str, *, speed: float) -> bytes:
        ...  # 16-bit mono PCM
```

Beside them: the two `__init__.py`; an `options.py` where a person may configure something (a dataclass,
one field an option: read, checked and handed to the worker without another line); its lock in `locks/`
with its `[[lock]]` row (`python -m scripts.deps.lock_engines macos_say`); its models, as above; its
tests at `tests/engines/tts/backends/macos_say/`; and the drawing (`OMNIA_INFER_UPDATE_GOLDEN=1 pytest
tests/architecture/test_drawings.py`). No list names an engine. A server that others wrote (vLLM,
llama.cpp) has no `worker/`: its `engine.py` builds the server's command line.

**A kind.** A folder `engines/<kind>/` with its `base.py`, its `worker/base.py` (what each engine's
worker does) and `worker/api.py` (the routes, a table of path to method); a value in
`client/schemas/values.py` (`Kind`; the client only grows); the request and the reply in
`client/schemas/openai/`; one router in `gateway/api/openai/<language, audio or vision>/` with its
`Endpoint`, and its line in `gateway/api/app.py`; `omnia-infer openapi > docs/openapi.json`. The Go
gateway worker passes on every path it does not serve itself.

**A step of every request.** A class in `gateway/pipeline/stages/` with the method of `Stage`, and its
place in `Pipeline.of`. It awaits only the rest of the way and what it itself waits for.

**A way to choose a replica.** `router/scorers/<name>/scorer.py` with a `Scorer` and
`@register_scorer("<name>")` (a `Filter` in `filters/`, a `Picker` in `pickers/`); a profile names it.

**A device.** `core/devices/probes/<name>/probe.py` with a `DeviceProbe` and `@register_device_probe`.

**A command.** `bootstrap/commands/<admin, node or tools>/<name>/command.py` with a `Command`, and its
place in `COMMANDS`.

**A page of the admin address.** `coordinator/admin/<page>/` with `routes.py` and `service.py`, wired in
`bootstrap/container.py` and `bootstrap/app.py`.

### What never moves

What never moves without a release note (and, since 1.0, only additively: see [Compatibility
promise](#compatibility-promise)): the commands and their flags, JSON lines and exit codes; the HTTP
routes, scopes, bodies and error codes; config keys (`[tenants]` and its `[tenants."<name>"]` keys among
them, `[engines.vllm] kv_events`, `kv_cpu_gib` and `local_tokenizer`, `[routing] overlap_credit`,
`[gateway] workers`); the `[kv]` extra's name; `agent --drain-seconds`, the gateway worker's exit 4 and
`POST /admin/gateway/recycle` (1.0); environment variables (`OMNIA_INFER_GATEWAY_SECRET`,
`OMNIA_INFER_GATEWAY_COMMAND` among them); `serve --workers` and the `gateway` command with its
`PROCESS.md`; the `omnia_infer.cli:main` entry point (and `python -m omnia_infer`); the agent protocol
and the agent process contract (`contracts/`, below); the client's module paths (`omnia_infer.client.*`)
and the files Omnia vendors; where an engine's locks lie (`engines/<kind>/backends/<engine>/locks/`);
and how an engine of ours is started (`python -m omnia_infer.engines.worker <its worker class's
module>:<class>`). An engine env prepared by an older version is re-pointed at the current worker
package when `serve` starts, and on another machine when its agent does.

## Dependencies

`deploy/deps/manifest.toml` is the one place a pin lives (architecture D39): every file taken
from outside is a URL, a size and a sha256, or a lock compiled from pinned roots, and each row
says what uses it. The installed gateway never reads it: modules and the Rust toolchain file are
generated from it, and each lock is compiled from its row.

| Table | One row is | Generated into |
|---|---|---|
| `[[tool]]` | a build-time toolchain and its version (`uv`, `rust`, `maturin`; CI reads them with `deps show`) | `native/rust/{kv-keys, tinyasr}/rust-toolchain.toml` (`rust`) |
| `[[python]]` | one python-build-standalone archive (minor version x target triple) | `engines/builds/pins.py` |
| `[[lock]]` | one engine x target's pip roots (a root may be a wheel's URL, `name @ https://...`, pinned in the lock by that URL), Python, index, `no_emit`, `overrides` (requirements that replace what the roots' metadata asks for: `uv pip compile --override`), `macos_target` (the oldest macOS its wheels may need, `MACOSX_DEPLOYMENT_TARGET`), `exclude_newer`, and its lock file's `lock_sha256`; `generated = false` for a hand-written lock (its sha256 checked only) | `engines/<kind>/backends/<engine>/locks/<os>-<arch>-<accelerator>.txt`, by `scripts/deps/lock_engines.py` |
| `[[binary]]` | an upstream archive (`member`: the binary inside it) | `engines/text/backends/llamacpp/pins.py` |
| `[[wheel]]` | an upstream wheel used as an archive (`origin = "upstream"`: cuBLAS), or one of ours (`origin = "ours"`: compiled from `source`, published to PyPI at its `url`, and installed by the omnia-infer extra that `install_into` names, `extra:kv`, which must admit its version) | `engines/builds/pins.py` (upstream ones) |
| `[[artifact]]`, `[[source]]` | a binary we build; a source tarball fetched at build time | `engines/builds/pins.py` (`ARTIFACTS`, `SOURCES`); the gateway worker's in `gateway/workers/go/pins.py` (`GATEWAY_WORKER`) |
| `[[bundle]]` | one platform's release kit, `omnia-infer-<version>-<os>-<arch>.zip`: its `url`, `version` and `platform`, no sha256 (it holds the wheel the pins are generated into); an `[[artifact]]` or one of our `[[wheel]]`s ships in it when it names it in `bundle`, with its `path` inside (and then no `url`) | `gateway/workers/go/pins.py` (`BUNDLES`; each member as a `BundleMember`) |
| `[[weights]]` | one catalog variant's files, `<model id>/<format>`: a Hugging Face `repo` at a `revision` (each file's `path`, written under `folder`), or a `url` per file | `library/catalog/entries/weights.py` (Kokoro's two rows also `engines/tts/backends/kokoro/worker/pins.py`, MiniLM's `engines/embeddings/backends/sentence_onnx/worker/pins.py`) |

`used_by` names what a row reaches: `engine:<registry name>`, `model:<catalog id>`,
`module:<dotted path>`, `test:<repository path>` or `ci:<workflow job>`. An engine implies its
module, that module's mirrored tests and every catalog model one of whose variants names it; a
model implies `tests/library/catalog/`; every row implies the module it is generated into; and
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
an install plan also updates `tests/library/catalog/catalog_golden.json`
(`OMNIA_INFER_UPDATE_GOLDEN=1`). Never edit a generated file or a lock by hand:
`tests/architecture/test_pins_are_generated.py` and `test_every_lock_is_in_the_manifest.py` fail
with the command to run.

## Kernels and extensions

Architecture §6.12 and D41. `extensions/` is our code inside servers that others wrote: faster kernels
for some models, and the few answers a stock server lacks. Every engine runs without it. It is real
code: never a `.patch` file (`tests/architecture/test_no_patch_files.py`), a submodule or a vendored
tree. `omnia_ext` and `omnia_infer` never import each other: the engine's `extension.py` builds a command
line, and that is all they share.

```
extensions/
  omnia_ext/
    base.py  registry.py  guard.py    the frame: an Optimisation, one engine's set of them, the
                                      versions they were tested with
    kernels/                          the op library: knows no engine, imports numpy (MLX on Apple's GPU)
      base.py  registry.py  dispatch.py
      metal/                          how a Metal kernel is loaded and built, for every op
      blocks/metal/{arithmetic, quantization, threading}/
                                      pieces of kernel code that several ops put together
      ops/<op>/                       one calculation
    mlx/                              inside mlx-lm's own server
      extension.toml                  which engine, which machines, [tested_with] which versions
      __main__.py  launcher.py        python -m omnia_ext.mlx: a model's options, then mlx-lm's server
      patches/                        what is changed in mlx-lm's own code, each once
      bindings/<op>/                  our kernel put behind MLX's own layer
      models/<family>/                which layers of a model family run which kernels
  tests/                              the same tree
  bench/                              kernels/ops/<op>/bench_<op>.py · mlx/models/<family>/, end to end
  ci.toml                             its module in CI's Native job
```

**An op** is a folder `extensions/omnia_ext/kernels/ops/<op>/`:

| File | Holds |
|---|---|
| `op.toml` | `[op]`: `name` (the folder's), `dims` (the shape it is selected on), `params`, `dtypes`; one `[[impl]]` per implementation: `name`, `backend` (`metal`, `cuda`, `hip`, `cpu`), `archs` (`apple-m1+` is that generation and later), `dtypes`, `priority`, `entry` (`metal.splitk:MetalQkv4`: a class in the op's folder), `experimental`, and `[impl.constraints]` per dim or parameter (an int, a list, or `{min, max, multiple_of}`) |
| `base.py` | the op's abstract base (a `Kernel`: `warmup(dtype, shape, params)` and the op's own `__call__`) |
| `spec.py` | the cases (shapes from a real model's `config.json`), input generators, the tolerance per dtype, and the bytes and FLOPs a case moves |
| `reference.py` | the op in numpy: what every implementation is checked against |
| `<backend>/` | that chip's implementations, each a subclass of the base (the registry refuses anything else); only chips with one have a folder |

Metal implementations build on `kernels/metal/source.py` (`MetalSource`: a body and the blocks it names,
one kernel per set of constants). A block's first line names the ops that use it; one with a single user
belongs in that op's folder, and a test compares both with the sources. An op may have two
implementations for one chip, as the fused decode ops do: `metal_exact` reproduces MLX's own summation
order (`arithmetic/mlx.h`), so its result equals the stock ops bit for bit, and `metal_v1` reads each row
split across a threadgroup (`threading/parallel_rows.h`, sized per shape by `RowGrid`), faster and equal
to the dtype's rounding; the higher priority is the default, a model's options pick the other.
`OpRegistry` reads every `op.toml` strictly: an unknown key, backend, dtype, constraint or name
is an error at start-up. `Dispatcher.select(op, dtype, shape, params)` takes the
highest-priority implementation whose backend, architecture, dtype and constraints hold, caches
it per key, and logs once why each other one was rejected; `kernel(...)` builds and warms it up,
and an implementation that fails to build is rejected with its error (the engine's stock path
runs). Authority, highest first: the model's choice, then the declarations. There is no global
switch: a kernel is an optimisation for particular models' ops.

**Optimisations and per-model options.** An optimisation is an `Optimisation` (`omnia_ext/base.py`) with
an `id` and the `ops` it runs: an op bound to one engine (`bindings/qmv4/`, id `qmv4`) or a model
family's wiring (`models/qwen3/`: id `qwen3.fused_decode`, the fused decode ops on every decoder layer,
or `qwen3.qmv4_mlp`, qmv4 on the MLP only). An op that only a family's wiring calls (the fused ones:
`qkv4`, `qkrope`, `qmvadd4`, `qmlp4`) has a binding that is no optimisation of its own: the wiring lists
it in its `ops`. Each registers itself into its engine's `OptimisationRegistry` (MLX's: `REGISTRY` in
`mlx/base.py`), which finds every folder of `bindings/` and `models/`: adding one is a new folder and
its tests, never an edit to a list. A catalog variant lists the ops it may run (`extensions =
("qmv4",)`) and names the optimisations it uses in `additional_config`, each with its options, in the
spirit of vLLM's `--additional-config`: `{"qwen3.qmv4_mlp": {"impl": "metal_v1"}}`; an op no table names
runs its own binding, and `"impl": "reference"` keeps the engine's stock path (the A/B side of an
end-to-end run). `apply(ctx, additional_config)` reads only its own table: one optimisation serves every
model that names it, each with its own options, and a model may name several. An unknown id, an id
running an op the model does not list, an unknown key in a table, or an implementation nobody declares
is warned about at the engine's start and ignored (the reference runs for the last); an op with no plug
point stops the start. `tests/library/catalog/test_models.py` checks each variant's ops and tables.

**Adding an op:** its folder as above; `pytest extensions/tests` (the CPU implementation runs
everywhere, Metal ones where a device is) and the three benchmark levels before it is on by
default: correctness against the reference for every implementation, dtype and case; the
microbenchmark (`python extensions/bench/kernels/ops/<op>/bench_<op>.py`: interleaved with the
engine's own op, JSON out, not slower on any shape beyond two of the baseline's standard
deviations); and end to end (`omnia-infer bench`, the model with `"impl": "reference"` and without,
interleaved runs). Then its binding (`extensions/omnia_ext/<engine>/bindings/<op>/`), and the catalog
variant's `extensions` and `additional_config`.

**How it reaches the engine.** With omnia-infer itself, as the code of our own engines does: the copy
every engine's environment is pointed at (`WorkerPackage`) has `omnia_ext` in it. No package of its own,
no checksum, no release row: a changed kernel is there after the next update. The mlx engine starts
through `python -m omnia_ext.mlx --served-model-name <id> [--ops ...] [--additional-config <json>] --
<mlx_lm.server arguments>` (the argv, D14) wherever that copy has it; on a machine that fails its checks
(no Metal, an mlx or mlx-lm outside `[tested_with]`) it serves stock. A lock that pins a version outside
`[tested_with]` fails `deps check` until the extension's tests have run with it and the file says so.

**For another engine:** `omnia_ext/<engine>/` with the same files, and an `extension.py` in that engine's
folder. What the two then have in common goes up into the frame.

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
one exception it names: `router/prompts/lanes/pool.py` (§6.13 rule 3, D31), which starts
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
- The Python side mirrors it by hand: frozen dataclasses (`core/contracts/agent/protocol.py`, and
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
  `Watch` long-poll, mirrored by `core/contracts/routing/` and written by the same
  `ProtoJson` (`core/contracts/wire.py`), with its own descriptor set, built the same way: `buf build
  contracts --path contracts/omnia/routing/v1/routing.proto --exclude-source-info
  --as-file-descriptor-set -o contracts/omnia/routing/v1/routing.descriptor.json`.
  `contracts/conformance/routing/v1/` adds `requests/` (what a request reads as) and
  `decisions/` (which replica each request goes to, and why): routing decisions are a contract
  (D21), replayed bit for bit. Its swap test (`tests/contracts/test_routing_swap.py`) runs a
  reader in its own process: `OMNIA_INFER_ROUTE_READER_COMMAND` (a JSON argv prefix; hidden,
  test only) replaces `python -m tests.fakes.route_reader`.
- `contracts/omnia/quota/v1/quota.proto` is the quota leases (D24): a gateway's `Lease` of its
  tenants' allowances from the coordinator's ledger, mirrored by `core/contracts/quota/terms.py`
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
| Gateway worker, as a client sees it (1.1) | `tests/contracts/test_gateway_http_swap.py` (`gateway/v1/http/`, recorded with `scripts/contracts/record_gateway_http.py`), `test_gateway_metrics_parity.py`, and the cluster, identity and chaos suites in `tests/bootstrap/shapes/` | `OMNIA_INFER_GATEWAY_COMMAND` |
| KV events (`kv.v1`) | the `kv/v1` vector tests (`keys/`, `streams/`, `render/`, `templates/`, `tokenizer/`) | replay the JSON vectors |
| HTTP | `tests/contracts/test_http_compat.py` (`contracts/http/v1/`) | compare a server's `/openapi.json` with the baseline |

Each variable is a JSON argv prefix, read by the tests only (never by a user's server), and
never named in the user guides.

**The Go reference agent** (`contracts/reference/go-agent/`, its README) is a second agent
written from `agent.proto` and `PROCESS.md` alone, in Go's standard library. CI's `Contracts`
job vets it, builds it at this version and runs both agent swap suites against it; it gates the
merge. It is never shipped. A change to the agent contract that it cannot follow is a change
the contract did not say enough about: fix the contract (or the Go agent), in the same PR.

**The Go gateway worker** (`native/go/gateway-worker`, 1.1, D44) is shipped, unlike the reference agent:
`[gateway] worker = "go"` runs it. Its module in CI's `Native` job (Linux, macOS and Windows;
`native/go/gateway-worker/ci.toml`) runs `gofmt`, `go vet` and its Go tests (every gateway.v1 vector and
the routing.v1 `requests/` vectors), builds it at this version with the manifest's `[[tool]] go`, and
runs the gateway swap suite, the HTTP transcripts, metrics parity and the cluster, identity and chaos
suites against it; the Linux leg rebuilds every pinned `[[artifact]]` and checks its sha256
(`scripts/build/gateway_worker.py --check`). A change to what the Python worker answers changes the HTTP
vectors: re-record them (`python scripts/contracts/record_gateway_http.py`), review the diff, and make
the Go worker answer the same in the same PR. Bumping the Go toolchain or changing the worker's code
changes its binaries: `python scripts/build/gateway_worker.py --print <version>` gives the rows' new
sizes and sha256s. On the Python side the gateway knows a worker only as a `GatewayWorker`
(`gateway/workers/`): another implementation is one subclass (its executable, and `prepare` if it must
be fetched) plus one branch in `GatewayWorkerSelector`.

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

A wheel that an engine's environment installs (`tinyasr-v0.1.0`, a `[release.github]` table) is attached
to the GitHub release of its tag, not to PyPI, and has no `[[wheel]]` row: the engine's locks pin it by URL
and sha256. So its tag comes first, then a `[[lock]]` row a platform that names the URL, `python -m
scripts.deps.lock_engines <engine>`, `omnia-infer deps generate`, and the engine's `builds`. An attached
file is never replaced: a change is a new version.
