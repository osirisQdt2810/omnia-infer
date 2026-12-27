# omnia-infer

Your own AI models behind one OpenAI-compatible address, built for
[Omnia](https://github.com/osirisQdt2810/omnia), the Anki add-on, and usable by any client that
speaks the OpenAI API. Run it on a GPU server, a Mac or an ordinary computer: no paid API, and
your notes and recordings only go to machines you chose.

## What you get

- **One address and one token.** A client connects to omnia-infer the way it connects to any other
  provider, and lists the models it offers.
- **Text, speech and images.** Definitions, examples and translations from a text model; spoken
  answers turned into text, with each word's timing and how sure the model is of it, from a
  speech model (Whisper); pictures for your cards from an image model.
- **Texts read aloud.** English in 54 voices (Kokoro) and Vietnamese in 25, from the North, the
  Centre and the South (VieNeu-TTS), on the processor alone (`/v1/audio/speech`).
- **Text off a page.** A scanned book page, a photo of one or a page of a PDF comes back as its
  text in reading order, columns and paragraphs kept, with where each word stands on the page
  (`/v1/ocr`); on a Mac it is read by macOS's own text recognition.
- **Words while you speak.** A live model (Parakeet on a Mac, Nemotron Speech on an NVIDIA GPU)
  writes what it hears as you talk, then decodes the whole sentence again once you stop, over
  one WebSocket (`/v1/audio/stream`); `/v1/models` names the languages each one follows live.
- **Speech or just noise.** While you record, a small model (Silero VAD, 2 MB, on the processor)
  says every 32 milliseconds how likely the sound is speech (`/v1/audio/activity`), so an app can
  start on your voice and not on a chair, a breath or chewing.
- **Models installed when you want them.** An install can start with no model at all. You
  download the text and speech models, for the processor or the GPU, later, from Omnia or from
  the command line; only then is anything downloaded. Every installed model can be used: each
  request names its model, and the processor or the GPU for it.
- **Only running when used.** A model loads with the first request that names it and stops after
  30 minutes without one, so nothing holds a GPU or memory between study sessions. Several models
  share a GPU while they fit; when one more does not, the least recently used one makes way.
- **Access you control.** Every request needs a token that you issued, and a revoked token stops
  working immediately. Only an admin token can download or remove models.
- **Easy to check.** `/health` answers without a token, with the server's version, so a client
  can tell whether a server is up, and new enough for it. `/metrics` (any token) counts requests,
  waits, model loads and refusals for Prometheus; every answer carries an `X-Request-Id` that
  also ends each log line about it; `omnia-infer bench` measures how fast a model answers
  ([watching and measuring it](docs/guidance/monitoring.md)).
- **Stable since 1.0.** The addresses, answers, error codes, settings, command line and metrics
  a client or a script relies on change only by additions until a 2.0, and anything a 2.0 will
  remove is announced before. A server with several gateway processes, or several GPU machines,
  is upgraded without failing requests ([upgrading](docs/guidance/upgrading.md)).

## Get started

| Your machine | Guide | What it runs |
|---|---|---|
| Mac with Apple Silicon | [Mac](docs/guidance/apple.md) | A text model on the Mac's GPU, speech on its processor |
| Linux with an NVIDIA GPU | [NVIDIA](docs/guidance/nvidia.md) | Text, speech and images on one 24 GB GPU |
| Linux with an AMD GPU | [AMD](docs/guidance/rocm.md) | Preview: not yet tried on AMD hardware |
| A Windows PC | [Windows](docs/guidance/windows.md) | Text and speech on an NVIDIA GPU, text on an AMD or Intel GPU, or both on the processor |
| Any computer | [CPU](docs/guidance/cpu.md) | A small text model and a speech model, no GPU needed |

Omnia can also install omnia-infer on the computer that runs Anki and run it for you:
[installed from Omnia](docs/guidance/from-omnia.md). To run it on a server and download its
models from Omnia: [a server you set up from Omnia](docs/guidance/managed-server.md).

Each guide ends with the values to enter in Omnia. After that, you can
[use it from other computers](docs/guidance/remote-access.md),
[share it fairly between several clients](docs/guidance/sharing.md) or
[change or add models](docs/guidance/models.md). Programs that set a server up on someone's behalf
use the admin API (`/admin/*`, its contract in [docs/openapi.json](docs/openapi.json)). To build a server of your own instead, see
[what Omnia expects from a server](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/server-contract.md).

## In this repository

| Folder | What it holds |
|---|---|
| `configs/` | Ready-made `[[models]]` blocks for models of your own ([change or add models](docs/guidance/models.md#a-model-of-your-own)) |
| `scripts/` | Install and run (`scripts/server/`), and the repository's build, release and CI tools |
| `native/`, `extensions/` | The native pieces (the Go gateway worker, the Rust KV keys), and our code inside other engines (faster kernels for MLX) |
| `deploy/` | Run it as a background service, and publish it over HTTPS |
| `docs/` | The guides above, [how it works](docs/architecture.md#the-flow), and the API contract (`openapi.json`) |
| `src/`, `tests/` | The server, its Python client and their tests: one folder for each station on the way of a request; the whole tree, and how to add a model or an engine, is in [CONTRIBUTING.md](CONTRIBUTING.md#code-layout) |

## The Python client

`omnia_infer.client` is the API contract as plain Python: every request and response shape
(`omnia_infer.client.schemas`), the stable error codes (`.errors`), a tolerant codec (`.codec`),
every path (`.api_paths`) and a small HTTP client (`InferClient` for `/v1`, `AdminClient` for
`/admin`) behind a `Transport` you can replace. It ships inside the `omnia-infer` package but uses
nothing beyond the Python standard library, so a program that cannot install FastAPI or httpx can
copy it instead: Omnia copies `omnia_infer/__init__.py` and `omnia_infer/client/` into the add-on.

`InferClient.models()` (`GET /v1/models`) lists every installed model with the modes it runs in,
those it runs in now, and its context window: `context_tokens`, what one request may hold,
prompt and answer together (0 for a kind with none), and `max_output_tokens` (0: no cap beyond
that window). A client sizes `max_tokens` from it; the gateway checks no request against it
(the model itself still refuses a prompt that does not fit).

What it downloads and keeps stays inside its home folder (this one, for a checkout): engines and
llama.cpp builds in `engines/`, models in `models/` (or the folder `serve --models-dir`,
`OMNIA_INFER_MODELS_DIR` or `[paths] models` names), CUDA libraries in `bin/`, tokens and logs in
`state/`, and its settings in `config.toml`. None of them is ever committed.

## Settings

`config.toml` in the home folder, read when `serve` starts; restart after a change. Each setting
is optional. An environment variable, where there is one, takes precedence.

| Table | Key | What it sets | Environment |
|---|---|---|---|
| `[devices]` | `max_gpus` | How many GPUs the server uses at once (1) | `OMNIA_INFER_MAX_GPUS` |
| `[devices]` | `max_offload` | The largest share of a model's weights kept in system memory to fit a GPU (0.25) | `OMNIA_INFER_MAX_OFFLOAD` |
| `[devices]` | `exclusive` | Never compute on a GPU another user computes on (true) | |
| `[queue]` | `load_wait_seconds` | How long a request waits for its model to load (300) | |
| `[paths]` | `models` | Where downloaded models are kept (`models/`) | `OMNIA_INFER_MODELS_DIR` |
| `[context."<model id>"]` | `ctx_size` | A text model's tokens for the whole server process (the catalog's) | `OMNIA_INFER_CTX_SIZE`, for every text model whose table sets none |
| `[context."<model id>"]` | `parallel` | Requests it answers at once; each holds `ctx_size / parallel`; for vLLM, its `--max-num-seqs` (the catalog's; vLLM: 256, vllm-metal: 16) | |
| `[context."<model id>"]` | `kv_cache_type` | How its KV cache is stored: `f16`, `q8_0`, `q4_0` (`f16`; vllm-metal: `f16` only). A key the model's engine does not use (MLX: all three; vllm-metal: a quantised cache) is ignored with a warning | |
| `[replicas."<model id>"]` | `max` | Copies of one model that may run at once, each on its own GPU, within `max_gpus` (1) | |
| `[logging]` | `format` | How the server's log lines look: `text` or `json` (`text`) | `OMNIA_INFER_LOG_FORMAT` |

What each does, and what it costs: [how models share the GPUs](docs/guidance/models.md#how-models-share-the-gpus)
[long prompts](docs/guidance/managed-server.md#long-prompts) and
[more than one copy of a model](docs/guidance/managed-server.md#more-than-one-copy-of-a-model).
