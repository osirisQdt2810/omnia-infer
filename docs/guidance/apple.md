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

### More speech models (1.2)

| Speech model | Where | Words right (single words) | A short answer in | Memory it needs | Pick it when |
|---|---|---|---|---|---|
| `whisper-small.en` | GPU | 61%; 94% when Omnia sends the expected answer | under 0.5 s | 1.9 GB | the recommended one for Voice Answer: short answers, any Mac |
| `parakeet-tdt-0.6b-v3` | processor | 65%, every sentence right | under 0.1 s | 2.2 GB | you answer in whole sentences, or in a European language |
| `parakeet-tdt-0.6b-v2` | processor | 51% | under 0.1 s | 2.1 GB | English sentences, a little less memory than v3 |
| `distil-whisper-small.en` | processor | 65%; 71% with the expected answer | about 1 s | 0.7 GB | your Mac has 8 GB and the GPU is busy |
| `distil-whisper-medium.en` | GPU | 71% | under 2 s | 2.2 GB | English, more accurate than small on sentences |
| `moonshine-base` | processor | 31% | under 0.1 s | 0.7 GB | very little memory to spare |
| `wav2vec2-phonemes-large` | processor | hears sounds, not words | about 0.2 s | 1.4 GB | the Pronunciation check's Sounds mode in Omnia |

Measured on an M4 with 16 GB, on single words and sentences read by the Mac's own voices. Parakeet
also runs on the GPU (same accuracy, 3 GB, slower to answer than on the processor), and so do
Distil-Whisper large-v3 (2.8 GB, about 3 s) and Moonshine tiny (0.5 GB, least accurate). Only
the Whisper models and `distil-whisper-small.en` use the expected answer that Omnia sends; the
others hear the take as it is.

GPU and processor are separate downloads of the same model: a model downloaded for the processor
must be downloaded again for the GPU. Removing a model removes both.

## Which engine runs Qwen3 4B

On the Mac's GPU, `qwen3-4b-instruct-2507-q4_k_m` runs on **vllm-metal** (vLLM for Apple
silicon) when the Mac has macOS 15 or newer, and on llama.cpp otherwise. Measured on an M4 with
16 GB, vllm-metal gives the fastest single answer (about 1.5 times llama.cpp's speed) and, when
several people use the server at once, three times llama.cpp's total.

What to expect from it:

- Preparing it downloads its runtime (about 520 MB) and the model in MLX's format (about 2.3
  GB), instead of the 2.5 GB file llama.cpp uses.
- It holds about 4 to 5 GB of memory while loaded.
- The first answer after the model has been idle (or after the server starts) takes about 25
  seconds while it loads; later answers start in a fraction of a second.

A server that ran Qwen3 4B on llama.cpp before this version shows it as not prepared on the
GPU: prepare and download it for the GPU again, as in "Set up", or keep llama.cpp as below.

To choose another engine, add this to the server's `config.toml` (in its home folder), naming
the engines in the order you prefer, then prepare and download the model for the GPU again, as
in "Set up", and restart the server:

```toml
[backends]
"text.gpu" = ["llamacpp"]
```

`"llamacpp"` loads in about 5 seconds and uses the least to download. `"mlx"` (Apple's MLX) is
also fast for one person, but uses much more memory when several requests arrive at once.

Preparing MLX also installs its **runtime add-ons**, part of the MLX runtime: omnia-infer's own
kernels for MLX. There is nothing to set: Qwen3 4B uses them on MLX, and writes its answers
about 5% faster (it reads your prompt at the same speed, and answers several requests at once
at the same speed as before). A server prepared before this version shows the MLX runtime as
"update available": prepare it again.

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
