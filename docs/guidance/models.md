# Change or add models

omnia-infer serves models in two ways, side by side: models installed from its pinned list, by
Omnia or from the command line, and models of your own, written by hand in its `config.toml`.
Every installed model can be used at once: a request names its model, and the server loads it
when it is not running yet.

## From the pinned list

| To | Run |
|---|---|
| See every model, in which mode (`cpu`, `gpu`) this machine can run it, and whether it is installed there | `.venv/bin/omnia-infer models list` (`--all` adds the ones it cannot run, `--kind text` one kind) |
| Install what a model needs to run in a mode (its engine, llama.cpp, GPU libraries). Every model on the same engine shares it: preparing one Whisper size prepares them all | `.venv/bin/omnia-infer models prepare <model> --mode gpu` |
| Download a model for a mode, once that mode is prepared. It is then installed, and loads on the first request that asks for it | `.venv/bin/omnia-infer models fetch <model> --mode gpu` |
| Free the disk a model takes (`--part weights` or `--part env` for one of the two). Its weights serve every mode, so removing them stops it wherever it runs. The env is its engine's: removing it leaves every model on that engine not prepared | `.venv/bin/omnia-infer models remove <model>` |

These commands work on a stopped server: while it runs, download and remove from Omnia's endpoint
card, or through the admin API with an admin token (`GET /admin/models`,
`POST /admin/models/<model>/prepare`, `POST /admin/models/<model>/fetch`,
`DELETE /admin/models/<model>`; the contract is [docs/openapi.json](../openapi.json)). Any token
may list the models; one without admin sees only those installed, in the modes they can run in.

## Words while you speak

Some speech models also transcribe live: the words appear while you talk, and once you stop the
whole sentence is decoded again, so a word misheard halfway is corrected. Omnia marks them "live"
in the Assistant's speech model picker; install one as any other model.

| Your machine | Live model | Languages |
|---|---|---|
| Mac with Apple Silicon | Parakeet TDT 0.6B v2 (GPU mode) | English |
| Mac with Apple Silicon | Parakeet TDT 0.6B v3 (GPU mode) | 25 European languages |
| Linux with an NVIDIA GPU | Nemotron Speech Streaming 0.6B (GPU mode; about 6 GB of the card) | English |

No live model follows Vietnamese yet: Omnia transcribes a Vietnamese question once you have
finished it, with Whisper.

## Texts read aloud

| Language | Model | Voices |
|---|---|---|
| English | `kokoro-82m` (about 360 MB) | 54 |
| Vietnamese | `vieneu-tts-v3-turbo` (about 520 MB) | 25: 15 from the North, 2 from the Centre, 8 from the South |
| Vietnamese, on a very small computer | `piper-vi_VN-vais1000-medium` (about 60 MB) | 1, plainer |

Install each as any other model, in CPU mode. They run on the processor of a Mac, a Linux or a Windows
computer and need no GPU. VieNeu-TTS takes about 1.5 GB of memory while it runs. On a recent Mac it says
a short sentence in under half a second.

A request names its voice. For VieNeu-TTS that is the voice's own name (`Phạm Tuyên`) or the name
without its marks (`pham-tuyen`); without one, Phạm Tuyên speaks.

| From | Women | Men |
|---|---|---|
| The North | Quỳnh Anh, Đoan Trang, Trúc Ly, Mai Anh, Ngọc Huyền, Ngọc Linh | Phạm Tuyên, Minh Đức, Hải Đăng, Adam bựa, Quốc Tuấn, Thanh Bình, Thiện Minh, Thiền Tâm Đức, Xuân Vĩnh |
| The Centre | Ngọc Trân | Quang Sơn |
| The South | Kim Thanh, Mỹ Duyên, Thục Đoan, Thùy Dung | Adam, Đức Trí, Minh Triết, Thái Sơn |

If something sounds wrong:

- **A single word is hard to make out**: ask for it again, since the model says a text a little
  differently each time, or give it a word more ("con mèo" for "mèo").
- **It is too fast or too slow**: a request's `speed` goes from 0.5 to 2; 1 is the voice's own pace.
- **An English word in a Vietnamese text** is read as English. A whole English text is better left to
  Kokoro.

## Text off a page

PP-OCRv6 reads the text off a page: a scanned book page, a photo of one, or one page of a PDF. It
gives the words back in reading order, a column at a time, with a blank line between paragraphs,
and where each word stands on the page. Install it as any other model (`pp-ocrv6-small`, CPU
mode, 31 MB); it needs no GPU.

| Your machine | What reads the page | Languages |
|---|---|---|
| Mac | macOS's own text recognition (Vision), about a third of a second a page | English, Vietnamese |
| Linux or Windows | PP-OCRv6 on the processor, about a second a page | English |

What to send: a PNG or JPEG image, or a PDF and the page to read (pages count from 0). A PDF page
is read at 200 dots per inch unless you ask for another resolution; small print reads better at
300. A photo is turned upright by its own orientation. A page over 50 million pixels is refused:
ask for a lower resolution.

If the words come back wrong:

- **Badly scanned or tilted pages** are straightened before they are read, but a blurred or
  very dark scan loses letters: scan again at 300 dots per inch.
- **Columns read across each other**: the gap between them was too narrow to see; crop the page
  to one column.
- **To read with PP-OCRv6 on a Mac too** (it is the more accurate of the two on poor scans), set
  `OMNIA_INFER_OCR_READER=model` before starting the server, then prepare and fetch the model once
  more (about 110 and 31 MB); `native` (or the default, `auto`) uses macOS's.

## Speech or just noise

Silero VAD listens to a live recording and says, every 32 milliseconds, how likely the sound is
speech. An app uses it to start on your voice and to ignore a chair, a breath, a fan or chewing,
which are as loud as speech but are not. Omnia's Voice Answer can listen this way (its **AI** tab
under *How noise is handled*).

Install it as any other model (`silero-vad`, CPU mode, 2 MB). It runs on the processor of any Mac,
Linux or Windows computer and needs no GPU. It knows no words and keeps no audio.

Run it on the computer you speak to when you can: each answer comes about 10 milliseconds after
the sound. On a server elsewhere, the way there and back is added to every answer.

If your voice is missed or a noise is taken for it, change the threshold in the app: the model only
says how likely speech is (0 to 1); 0.5 is a good start.

## The processor or the GPU, per request

A model installed for both the processor (CPU) and the GPU can run in either, even in both at
once. Each request says which in its `X-Omnia-Mode` header (`cpu` or `gpu`), and Omnia sends it
with every request. Without it, omnia-infer uses the mode the model is running in now, else the
GPU when the model is installed for it and the GPU can run it, else the processor. A request
naming a mode the model is not installed in is answered `model_not_installed`: it is never moved
to the other mode on its own.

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
  run through CUDA (the first one also downloads NVIDIA's cuBLAS libraries, once); plan on about
  1.5 GB of GPU memory for `small.en`, 3 GB for `medium` and 5 GB for `large-v3`. On a Mac with
  Apple Silicon they run on the Mac's GPU in GPU mode: about 1.8 GB for `small.en`, 3.1 GB for
  `medium`, 2.9 GB for `large-v3-turbo` and 3.3 GB for `large-v3` (which and how fast:
  [Mac with Apple Silicon](apple.md#which-speech-model)). On an AMD or an Intel GPU they run on
  the processor.
- **More speech models on a Mac (1.2):** Parakeet TDT 0.6B v2 (English) and v3 (25 European
  languages), Distil-Whisper large-v3, medium.en and small.en (English only), Moonshine tiny and
  base (English, very small), and `wav2vec2-phonemes-large`, which hears sounds instead of words
  for Omnia's Pronunciation check. Parakeet, Moonshine and the sounds model run on a Mac with
  Apple Silicon only, for now; Distil-Whisper runs wherever Whisper does. Which to pick:
  [More speech models](apple.md#more-speech-models-12). The sounds model writes down how each
  word should sound with espeak-ng, installed with it; set `OMNIA_INFER_G2P=cmudict` to use the
  CMU pronouncing dictionary instead (English only). espeak-ng is GPL-3.0 software, installed as
  a separate package into that model's own environment.
- **A very small speech model for a processor:** `tinyasr-en-es-it-pt` (34 MB to download, about
  150 MB of memory) hears English, Spanish, Italian and Portuguese. Try it for whole sentences on
  a computer with little to spare; how accurate it is there has not been measured. **For single words, such as short answers on a card, use a
  Whisper model:** TinyASR often answers a single word with nothing. It does not guess the
  language: say it in the request, or it takes English. It runs on Apple Silicon, and on Linux and
  Windows with an x86_64 processor; never on a graphics card, which it does not need.

## How fast a model runs here

For each text model, `models list` and Omnia's endpoint card say how fast it answers on this
machine, as "about N tokens/s". Before anything is downloaded it is an estimate, from what the
machine's processor or GPU can read a second and how much of the model each word needs. A text
model too slow to be useful here (under 5 tokens a second) is shown as not available, with its
speed in the reason; a large model with few active parts, such as Gemma 4 26B-A4B, can be fast
enough on a processor with plenty of memory.

After you prepare a mode, and after the first download for it, omnia-infer runs the smallest
downloaded text model for a few seconds to measure this machine: from then on the speeds say
"measured" and are corrected for it. It never measures while the GPU is busy with another
model, yours or anyone else's, and takes at most 30 seconds. To measure again, for example
after a driver update, stop the server and run
`.venv/bin/omnia-infer models calibrate <a downloaded text model> --mode gpu`.

A GPU omnia-infer does not recognise (an AMD or Intel card through Vulkan) shows no speed until
it has been measured once. Speech, voice and image models show none.

## A model of your own

A `[[models]]` block in the server's `config.toml` (in its home folder) serves a model the pinned
list does not have, as written. Omnia lists it under its `id`, and cannot change it. The files in
`configs/` hold ready-made blocks to copy.

| Setting | Meaning |
|---|---|
| `id` | The name Omnia shows, and sends back when it asks for this model. Up to 64 letters, digits, `.`, `_` and `-`, starting with a letter or digit |
| `kind` | `text`, `image`, `embeddings`, `stt` (speech recognition), `tts` (speech), `vad` (voice activity) or `ocr` (text off a page) |
| `engine` | What runs the model (see below) |
| `required_mib` | GPU memory the model needs, so it only starts where there is room |
| `probe` | `cpu` runs it on the processor while the other models use the GPU |
| `[models.options]` | The engine's own settings. `model` names the model to download |

| Engine | Runs on | What `model` is | Other options |
|---|---|---|---|
| `mlx` | Mac | An MLX model from Hugging Face, such as those under `mlx-community` | `max_tokens` |
| `vllm` | NVIDIA, AMD | A Hugging Face model | `max_model_len`, `gpu_memory_utilization`, `memory_margin_gib` |
| `llamacpp` | Every platform | A local `.gguf` file, or `hf_repo = "<repo>:<quantization>"` instead. With both, `model` names a file in that repo | `ctx_size`, `gpu_layers`, `binary` |
| `diffusers` | NVIDIA, AMD (Mac and CPU untried) | A Hugging Face image model | `steps`, `guidance`, `cpu_offload` |

The engine runs in the environment `models prepare` installed for it when a pinned model already
uses it; otherwise install it into omnia-infer's own environment first (for example
`.venv/bin/pip install vllm`). With vLLM, `gpu_memory_utilization` is the most of the GPU it asks
for: it asks for less when less is free when it starts.

A newly named model is downloaded on its first request. Restart omnia-infer after a change: a
block with a mistake is skipped, and the server's output names the mistake.

## How models share the GPUs

Models are not given a GPU each: several share one while their memory fits, and omnia-infer uses
at most `max_gpus` GPUs at once (one by default). When a request needs a model that is not
running, it is placed, in this order:

1. on a GPU omnia-infer already uses, when the model fits there beside the others;
2. on another free GPU, while fewer than `max_gpus` are in use (never one another user computes
   on, below);
3. in the place of models that are idle, the least recently used first: they are unloaded;
4. with part of its weights in the computer's memory instead of on the GPU, for text models on
   llama.cpp or vLLM (not image models), when that part is at most `max_offload` of the weights
   (a quarter by default) and the memory has room. It answers more slowly that way, which is why
   the share is capped;
5. otherwise it waits for the models there to finish what they are doing. The least recently
   used ones that would make room take no new requests, finish the ones they have, and are
   unloaded; then the new model loads, and the requests that waited for the old ones load them
   again in turn. Loads wait first come, first served, so a model that is asked for all the time
   cannot keep another waiting forever.

Nothing a model is answering is ever cut off to make room. A request waits at most
`load_wait_seconds` (five minutes by default) for its model to load; past that it is answered
`model_not_ready` with a `Retry-After` header, and the model keeps loading. A model always runs on
one GPU. `GET /admin/status` (any token) shows each running model's GPU and the share of it kept
in memory; `GET /admin/models` shows the same per mode.

```toml
[devices]
max_gpus = 2        # or OMNIA_INFER_MAX_GPUS=2 (it takes precedence)
max_offload = 0.25  # or OMNIA_INFER_MAX_OFFLOAD; 0 never keeps weights in memory

[queue]
load_wait_seconds = 300
```

Restart omnia-infer after a change. `max_gpus = 1` keeps every model on one GPU, as
`single_device = true` did before 0.8 (that setting is gone).

## Other settings

- **Where downloaded models are kept** (`models/` in the home folder by default): give
  `--models-dir <folder>` (to `serve` and `models`), set
  `OMNIA_INFER_MODELS_DIR`, or add to `config.toml`, first one given wins. In `config.toml` a
  relative folder is read from the home folder:

  ```toml
  [paths]
  models = "/data/omnia-models"
  ```

  New downloads go there; what `models prepare` installs stays in the home folder. Models
  downloaded into another folder before are not moved: one is not installed there until it is
  fetched again, unless you move its folder there yourself first.
- **How long a model may sit unused before it stops** (30 minutes by default): set from the
  endpoint card in Omnia, between 1 minute and one day, without a restart (`PUT /admin/settings`
  for other programs). The card's GPU row sets it for the models on the GPU alone.
- **A busy GPU:** when no GPU omnia-infer may use can take a model, and nothing of its own there
  could make room (another user's programs hold it), a request is answered `engine_busy` (or
  `gpu_unavailable` when the model ran out of memory starting), with a `Retry-After` header; it
  works again once the GPU frees up. How models share the GPUs is below.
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
