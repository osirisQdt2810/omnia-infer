# Windows

Runs a text model and a speech-recognition model on a Windows PC: on an NVIDIA GPU, on an AMD or
Intel GPU through its Vulkan driver (speech then runs on the processor), or on the processor when
there is no GPU it can use. omnia-infer downloads the right build of llama.cpp, the speech engine,
the models and the libraries they need itself.

Most people do not need this guide: Omnia can install and run omnia-infer for you, with no
terminal ([installed from Omnia](from-omnia.md)). Follow it to run omnia-infer on its own.

**You need:** Windows 10 or 11 on a 64-bit PC, Python 3.10 or newer from
[python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH" when installing),
and about 6 GB of free disk.

## Set up

Open a Command Prompt in this repository's folder (download it from GitHub as a ZIP and unpack
it, if you do not use git).

1. Create its environment: `py -3 -m venv .venv`
2. Install omnia-infer into it: `.venv\Scripts\pip install -e .`
3. Create the server's home in this folder: `.venv\Scripts\omnia-infer init`
4. See what this PC can run: `.venv\Scripts\omnia-infer models list`.
   Each model is listed with each mode (`cpu`, `gpu`): `available`, `blocked` or `no_build`, and
   the ones that suit this PC are marked `recommended`. `.venv\Scripts\omnia-infer engines` says
   why an engine cannot run a mode here.
5. Prepare the engines. For the GPU:
   `.venv\Scripts\omnia-infer models prepare qwen3-4b-instruct-2507-q4_k_m --mode gpu`, then
   `.venv\Scripts\omnia-infer models prepare whisper-large-v3-turbo --mode gpu`.
   For the processor, prepare `qwen3-1.7b-q4_k_m` and `whisper-small.en` with `--mode cpu`.
   The CUDA build of llama.cpp is the largest (about 770 MB, with NVIDIA's runtime); the others are
   under 40 MB. With an NVIDIA GPU, speech recognition also downloads NVIDIA's cuBLAS libraries
   (about 570 MB, once).
6. Download the models. For the GPU:
   `.venv\Scripts\omnia-infer models fetch qwen3-4b-instruct-2507-q4_k_m --mode gpu`, then
   `.venv\Scripts\omnia-infer models fetch whisper-large-v3-turbo --mode gpu`
   (with `--mode cpu` and the processor's models for the processor). Each is then installed, and
   loads on the first request that asks for it.
7. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv\Scripts\omnia-infer token issue my-pc --admin`. With `--admin`, Omnia can download and
   remove models, for the GPU or the processor, from the endpoint card later.

Every download is checked against its known size and fingerprint before it is used, and refused
up front when the disk does not have room for it.

## Run

`.venv\Scripts\omnia-infer serve --port 8741` (it serves on `http://127.0.0.1:8741`). Closing the
window, or Ctrl+C, stops it and the model with it. `http://127.0.0.1:8741/health` answers, with
no token, with `"status": "ok"` and the omnia-infer version.

**More than one gateway process** (`[gateway] workers`, see
[Use more CPU cores](managed-server.md#use-more-cpu-cores)) adds no speed on Windows with the
Python workers: Windows lets only one of them take connections. The native worker (since 1.1,
`worker = "go"` beside `workers`, same page) is built for Windows on x86-64 and has no such
limit: every worker takes connections, so a busy Windows server can use it. Since 1.0, when one of them crashes, omnia-infer opens
its port again and starts them all anew (before, nothing took connections until a restart): the
requests being answered finish, connections waiting at that moment are reset, and new ones wait
a second or two. With the Python workers, leave it at 1 on Windows.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8741/v1` |
| API key | your token |
| Text model | the text model you downloaded in step 6 |
| Speech model | the speech model you downloaded in step 6 |

The card says how fast each text model answers on this PC, measured once its mode is prepared
and a model downloaded ([how fast a model runs here](models.md#how-fast-a-model-runs-here)).

## When the GPU is not used

Omnia's endpoint card shows why a mode cannot use the GPU:

| It says | What to do |
|---|---|
| `no_gpu` | No GPU was found. Use the processor (`--mode cpu`). |
| `driver_missing` | A GPU is there but its driver is not (the message names NVIDIA, or AMD or Intel). Install the driver from the GPU's maker, then run `models list` again. |
| `driver_too_old` | The NVIDIA driver is older than the CUDA build needs (it names both versions). Update the driver; until then the GPU is not used (not even through Vulkan). |
| `unsupported_os` | An AMD GPU was found through ROCm, which is not used on Windows. Install or update AMD's driver, which brings Vulkan. |

If `serve` starts but the first answer fails and the model's log (in `state\logs\`) is empty,
your antivirus may have blocked `llama-server.exe`. Allow it, or the `engines` folder, and try
again.
