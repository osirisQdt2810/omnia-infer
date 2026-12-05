# Windows

Runs a text model and a speech-recognition model on a Windows PC: on an NVIDIA GPU, on an AMD or
Intel GPU through its Vulkan driver (speech then runs on the processor), or on the processor when
there is no GPU it can use. omnia-infer downloads the right build of llama.cpp, the models and the
libraries they need itself.

Most people do not need this guide: Omnia can install and run omnia-infer for you, with no
terminal ([installed from Omnia](from-omnia.md)). Follow it to run omnia-infer on its own.

**You need:** Windows 10 or 11 on a 64-bit PC, Python 3.10 or newer from
[python.org](https://www.python.org/downloads/) (tick "Add python.exe to PATH" when installing),
and about 6 GB of free disk.

## Set up

Open a Command Prompt in this repository's folder (download it from GitHub as a ZIP and unpack
it, if you do not use git).

1. Create its environment: `py -3 -m venv .venv`
2. Install omnia-infer, with its speech engine, into it: `.venv\Scripts\pip install -e .[stt]`
3. See what this PC can run: `.venv\Scripts\omnia-infer capabilities`.
   It says whether the GPU can be used, and on which backend (`cuda` or `vulkan`). When it
   cannot, it says why (see [when the GPU is not used](#when-the-gpu-is-not-used)). It also names
   the recommended text and speech models for the processor and for the GPU.
4. Write the config. For the GPU:
   `.venv\Scripts\omnia-infer init --mode gpu --text qwen3-4b-instruct-2507-q4_k_m --stt whisper-large-v3-turbo --port 8741`.
   For the processor:
   `.venv\Scripts\omnia-infer init --mode cpu --text qwen3-1.7b-q4_k_m --stt whisper-small.en --port 8741`.
5. Download llama.cpp's server for the backend `capabilities` named (`cpu`, `cuda` or `vulkan`):
   `.venv\Scripts\omnia-infer engines fetch llamacpp --backend cuda`.
   The CUDA build is the largest (about 770 MB, with NVIDIA's runtime); the others are under
   40 MB.
6. Download the models you chose in step 4, one at a time:
   `.venv\Scripts\omnia-infer models fetch qwen3-4b-instruct-2507-q4_k_m`
7. With an NVIDIA GPU, speech recognition also needs NVIDIA's cuBLAS libraries (about 570 MB, once):
   `.venv\Scripts\omnia-infer engines fetch cuda-libs`, then run step 4 again so the config
   names them.
8. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv\Scripts\omnia-infer token issue my-pc --admin`. With `--admin`, Omnia can change the
   models and the mode from the endpoint card later, downloading what they need itself.

Every download is checked against its known size and fingerprint before it is used, and refused
up front when the disk does not have room for it.

## Run

`.venv\Scripts\omnia-infer serve` (it serves on `http://127.0.0.1:8741`). Closing the window, or
Ctrl+C, stops it and the model with it.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8741/v1` |
| API key | your token |
| Text model | the text model you chose in step 4 |
| Speech model | the speech model you chose in step 4 |

## When the GPU is not used

`capabilities` gives a reason for a GPU it will not use:

| It says | What to do |
|---|---|
| `no_gpu` | No GPU was found. Use the processor (`--mode cpu`). |
| `driver_missing` | A GPU is there but its driver is not (the message names NVIDIA, or AMD or Intel). Install the driver from the GPU's maker, then run `capabilities` again. |
| `driver_too_old` | The NVIDIA driver is older than the CUDA build needs (it names both versions). Update the driver. If a Vulkan driver is present, the GPU is used through it meanwhile. |
| `unsupported_os` | An AMD GPU was found through ROCm, which is not used on Windows. Install or update AMD's driver, which brings Vulkan. |

If `serve` starts but the first answer fails and the model's log (in `state\logs\`) is empty,
your antivirus may have blocked `llama-server.exe`. Allow it, or the `bin` folder, and try again.

If speech fails on an NVIDIA GPU with a message about `cublas64_12.dll`, run step 7, then step 4
again, and restart.
