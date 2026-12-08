# Change or add models

omnia-infer serves models in two ways, side by side: models chosen from its pinned list, by Omnia
or from the command line, and models of your own, written by hand in its `config.toml`.

## From the pinned list

| To | Run |
|---|---|
| See every model, and in which mode (`cpu`, `gpu`) this machine can run it | `.venv/bin/omnia-infer models list` (`--all` adds the ones it cannot run, `--kind text` one kind) |
| Install what a model needs to run in a mode (its engine, llama.cpp, GPU libraries). Every model on the same engine shares it: preparing one Whisper size prepares them all | `.venv/bin/omnia-infer models prepare <model> --mode gpu` |
| Download a model ahead of time | `.venv/bin/omnia-infer models fetch <model> --mode gpu` |
| Choose what the server serves, downloading what is missing | `.venv/bin/omnia-infer selection set --text <model>:gpu --stt <model>:cpu --image <model>:gpu` |
| See what it serves | `.venv/bin/omnia-infer selection show` |
| Free the disk a model takes (`--part weights` or `--part env` for one of the two). The env is its engine's: removing it leaves every model on that engine not prepared | `.venv/bin/omnia-infer models remove <model>` |

These commands work on a stopped server: while it runs, choose from Omnia's endpoint card, or
through the admin API with an admin token (`GET /admin/models`, `POST /admin/models/<model>/prepare`,
`PUT /admin/selection`, `DELETE /admin/models/<model>`; the contract is
[docs/openapi.json](../openapi.json)). `selection set` replaces the speech models with the ones it
names, so name every speech model you want to keep.

### Examples

- **A better text model on a 16 GB Mac or a small GPU:** `qwen3-4b-instruct-2507-q4_k_m` (about
  2.5 GB) instead of `qwen3-1.7b-q4_k_m`.
- **Gemma 4 on a 24 GB NVIDIA card:** `gemma-4-26b-a4b-it` (about 17 GB) runs on llama.cpp's CUDA
  build. It gives better Vietnamese and fewer stray characters than the 14B Qwen, and starts in
  about 12 seconds. The prebuilt CUDA build needs a recent Linux (glibc 2.38, Ubuntu 24.04); on an
  older one, build `llama-server` yourself and tell omnia-infer to use it
  ([using your own llama-server](managed-server.md#using-your-own-llama-server)).
- **Speech recognition:** the Whisper sizes are `tiny`, `base`, `small`, `medium` (each also as
  `.en`, English only and better at it), `large-v3` and `large-v3-turbo`. On an NVIDIA GPU they
  run through CUDA (the first one also downloads NVIDIA's cuBLAS libraries, once); on a Mac, an
  AMD or an Intel GPU they run on the processor. Plan on about 1.5 GB of GPU memory for
  `small.en`, 3 GB for `medium` and 5 GB for `large-v3`.

## A model of your own

A `[[models]]` block in the server's `config.toml` (in its home folder) serves a model the pinned
list does not have, as written. Omnia lists it under its `id`, and cannot change it. The files in
`configs/` hold ready-made blocks to copy.

| Setting | Meaning |
|---|---|
| `id` | The name Omnia shows, and sends back when it asks for this model. Up to 64 letters, digits, `.`, `_` and `-`, starting with a letter or digit |
| `kind` | `text`, `image` or `stt` (speech recognition) |
| `engine` | What runs the model (see below) |
| `required_mib` | GPU memory the model needs, so it only starts where there is room |
| `probe` | `cpu` runs it on the processor while the other models use the GPU |
| `[models.options]` | The engine's own settings. `model` names the model to download |

| Engine | Runs on | What `model` is | Other options |
|---|---|---|---|
| `mlx` | Mac | An MLX model from Hugging Face, such as those under `mlx-community` | `max_tokens` |
| `vllm` | NVIDIA, AMD | A Hugging Face model | `max_model_len`, `gpu_memory_utilization`, `memory_margin_gib` |
| `llamacpp` | Every platform | A local `.gguf` file, or `hf_repo = "<repo>:<quantization>"` instead. With both, `model` names a file in that repo | `ctx_size`, `gpu_layers`, `binary` |
| `diffusers` | NVIDIA, AMD (Mac and CPU untried) | A Hugging Face image model | `steps`, `cpu_offload` |

The engine runs in the environment `models prepare` installed for it when a pinned model already
uses it; otherwise install it into omnia-infer's own environment first (for example
`.venv/bin/pip install vllm`). With vLLM, `gpu_memory_utilization` is the most of the GPU it asks
for: it asks for less when less is free when it starts.

A newly named model is downloaded on its first request. Restart omnia-infer after a change: a
block with a mistake is skipped, and the server's output names the mistake.

## Other settings

- **Where downloaded models are kept** (`models/` in the home folder by default): give
  `--models-dir <folder>` (to `serve`, `models` and `selection`), set
  `OMNIA_INFER_MODELS_DIR`, or add to `config.toml`, first one given wins. In `config.toml` a
  relative folder is read from the home folder:

  ```toml
  [paths]
  models = "/data/omnia-models"
  ```

  New downloads go there; what `models prepare` installs stays in the home folder. Models
  downloaded into another folder before are not moved: one is downloaded again when it is
  picked, unless you move its folder there yourself first.
- **How long a model may sit unused before it stops** (30 minutes by default): set from the
  endpoint card in Omnia, between 1 minute and one day, without a restart (`PUT /admin/settings`
  for other programs). The card's GPU row sets it for the models on the GPU alone.
- **A busy GPU:** when the GPU a model needs is taken (another model, or another user, holds it),
  a request is answered `engine_busy` (or `gpu_unavailable` when it lacks the memory), with a
  `Retry-After` header; it works again once the GPU frees up.
- **Other users' GPUs** (`[devices] exclusive`, on by default): a model starts only on a GPU
  where every program computing on it runs as the same system user as omnia-infer, or where
  nothing runs at all. A GPU another user computes on is never used, even when it has room, and
  their programs are never touched. When every GPU is in use by another user, a request is
  answered `gpu_unavailable` with the reason `in_use_by_another_user`; it works again once one
  is left to you. This is checked each time a model starts: a model already running keeps its
  GPU when someone else starts on it later. `omnia-infer devices`, and `GET /admin/machine`
  (an admin token) for each GPU, say whether it can be used and why, without naming anyone.
  To share GPUs as before 0.7.2, add to `config.toml` and restart:

  ```toml
  [devices]
  exclusive = false
  ```

  On NVIDIA and AMD (ROCm) the owners are read from the GPU's process list. A program that list
  does not show (often one in another container) is not seen. On a Mac, and on a GPU used through
  Vulkan, the owners cannot be read, so placement there works as before.
- **vLLM's headroom** (`[engines.vllm] memory_margin_gib`, 2 by default): vLLM leaves this many
  GiB of the GPU free beyond what it takes. Raise it if vLLM fails to start for lack of memory on
  a GPU others also use, then restart. A `memory_margin_gib` option on a model takes precedence.
  When vLLM (or
  another engine) runs out of GPU memory while it starts, the request is answered
  `gpu_unavailable` with the reason `insufficient_memory`.

  ```toml
  [engines.vllm]
  memory_margin_gib = 3
  ```
