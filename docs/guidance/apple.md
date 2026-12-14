# Mac with Apple Silicon

Runs a small text model and a speech-recognition model on the Mac's own GPU (Metal), for
definitions, examples, translations and spoken answers. There is no image model on the Mac yet.

**You need:** a Mac with an M-series chip and macOS 14 or newer, Python 3.10 or newer, and about
4 GB of free disk.

## Set up

1. Install: `scripts/server/install.sh`.
   If your `python3` is older than 3.10, name a newer one: `PYTHON=python3.12 scripts/server/install.sh`.
2. Create the server's home in this folder: `.venv/bin/omnia-infer init`
3. See what this Mac can run: `.venv/bin/omnia-infer models list`
4. Prepare the engines, both on the GPU:
   `.venv/bin/omnia-infer models prepare qwen3-1.7b-q4_k_m --mode gpu`, then
   `.venv/bin/omnia-infer models prepare whisper-large-v3-turbo --mode gpu`
5. Download the models (about 1.1 GB and 1.6 GB):
   `.venv/bin/omnia-infer models fetch qwen3-1.7b-q4_k_m --mode gpu`, then
   `.venv/bin/omnia-infer models fetch whisper-large-v3-turbo --mode gpu`
6. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-mac --admin`

## Run

`.venv/bin/omnia-infer serve --port 8731`

It serves on `http://127.0.0.1:8731` for as long as the terminal stays open, and Ctrl+C stops it.
`http://127.0.0.1:8731/health` answers, with no token, with `"status": "ok"` and the omnia-infer
version.

A model loads in a few seconds whenever it has been idle (a speech model up to about 20 seconds
the first time), and text answers take under a second.

## Which speech model

| Speech model | On the GPU | Memory it needs | Pick it when |
|---|---|---|---|
| `whisper-large-v3-turbo` | a short answer in 2.5 to 3 s; 30 s of speech in about 3.5 s | 2.9 GB | the recommended one: accurate in every language |
| `whisper-medium.en` | a short answer in 1.5 to 2 s; 30 s in about 3.5 s | 3.1 GB | you only ever answer in English |
| `whisper-small.en` | a short answer in under 1 s | 1.8 GB | your Mac has 8 GB |
| `whisper-large-v3` | a short answer in 3 to 4 s; 30 s in about 6.5 s | 3.3 GB | turbo misses words you said |

Measured on an M4 with 16 GB beside `qwen3-4b-instruct-2507-q4_k_m`. On the processor the same
answers take two to five times longer: `medium` takes about 7 seconds for a short answer.
Answers are faster when Omnia knows the language of the card.

GPU and processor are separate downloads of the same model: a model downloaded for the processor
must be downloaded again for the GPU. Removing a model removes both.

## Qwen3 4B on MLX

`qwen3-4b-instruct-2507-q4_k_m` also comes in MLX's own 4-bit format, run by Apple's MLX instead
of llama.cpp. llama.cpp stays the default. To have the Mac's GPU answer text with MLX, add this
to the server's `config.toml` (in its home folder):

```toml
[backends]
"text.gpu" = ["mlx", "llamacpp"]
```

Then prepare and download the model for the GPU again, as in "Set up" (the MLX files are their
own download, about 2.3 GB), and restart the server.

Preparing MLX also installs its **runtime add-ons**, part of the MLX runtime: omnia-infer's own
kernels for MLX. There is nothing to set; they are not switched on for any model yet. A server
prepared before this version shows the MLX runtime as "update available": prepare it again.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8731/v1` |
| API key | your token |
| Text model | `qwen3-1.7b-q4_k_m` (press ↻ Load models and pick it) |
| Speech model | `whisper-large-v3-turbo` |

On a Mac with 16 GB, `qwen3-4b-instruct-2507-q4_k_m` answers better: prepare and download it the
same way, or download it from Omnia's endpoint card. For other models, see
[change or add models](models.md); each text model's line there says how fast it answers on
this Mac ([how fast a model runs here](models.md#how-fast-a-model-runs-here)). Omnia can also
install and run all of this for you:
[installed from Omnia](from-omnia.md).
