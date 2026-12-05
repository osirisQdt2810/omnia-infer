# Any computer, no GPU

Runs a small text model on the processor with llama.cpp. It is slower than a GPU, but works on any
Mac or Linux computer. On Windows, follow the [Windows guide](windows.md) instead.

**You need:** macOS or Linux, Python 3.10 or newer, and about 2 GB of free disk. omnia-infer
downloads llama.cpp itself: you do not need to install it.

## Set up

1. Install: `scripts/install.sh cpu`
2. See what this computer can run, and which model it recommends: `.venv/bin/omnia-infer capabilities`
3. Write the config for the CPU and the recommended model, served on port 8741:
   `.venv/bin/omnia-infer init --mode cpu --model qwen3-1.7b-q4_k_m --port 8741`
4. Download llama.cpp's server (under 25 MB): `.venv/bin/omnia-infer engines fetch llamacpp --backend cpu`
5. Download the model (about 1.1 GB): `.venv/bin/omnia-infer models fetch qwen3-1.7b-q4_k_m`
6. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-computer`

Each download is checked against its known size and fingerprint before it is used. They are kept
in this folder: llama.cpp in `bin/`, the model in `.model-cache/`.

## Run

`.venv/bin/omnia-infer serve` (it serves on `http://127.0.0.1:8741`).

On an M4 Mac the first answer after a start took about 15 seconds, while the model loaded, and
the answers after it about half a second. A slower processor takes longer.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8741/v1` |
| API key | your token |
| Text model | `qwen3-1.7b-q4_k_m` |

Omnia can also install and run all of this for you, with no terminal: see
[installed from Omnia](from-omnia.md).

## A larger model

`qwen3-4b-instruct-2507-q4_k_m` (about 2.5 GB, needs about 3.3 GB of free memory) answers better
and more slowly. Run steps 3 and 5 again with its name, restart, and pick it in Omnia.
