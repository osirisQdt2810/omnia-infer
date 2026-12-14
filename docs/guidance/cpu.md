# Any computer, no GPU

Runs a small text model and a speech-recognition model on the processor. It is slower than a GPU,
but works on any Mac or Linux computer. On Windows, follow the [Windows guide](windows.md)
instead.

**You need:** macOS or Linux, Python 3.10 or newer, and about 3 GB of free disk. omnia-infer
downloads llama.cpp, the speech engine and the models itself: you do not need to install them.

## Set up

1. Install: `scripts/server/install.sh`
2. Create the server's home in this folder: `.venv/bin/omnia-infer init`
3. See what this computer can run: `.venv/bin/omnia-infer models list`.
   Each model is listed with each mode (`cpu`, `gpu`): `available`, `blocked` (this computer lacks
   what it needs) or `no_build`, and the ones that suit it are marked `recommended`.
4. Prepare the engines the two models need, on the processor (llama.cpp, under 25 MB, and the
   speech engine):
   `.venv/bin/omnia-infer models prepare qwen3-1.7b-q4_k_m --mode cpu`, then
   `.venv/bin/omnia-infer models prepare whisper-small.en --mode cpu`
5. Download the models (about 1.1 GB and 0.5 GB):
   `.venv/bin/omnia-infer models fetch qwen3-1.7b-q4_k_m --mode cpu`, then
   `.venv/bin/omnia-infer models fetch whisper-small.en --mode cpu`
6. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-computer --admin`.
   `--admin` lets Omnia download and remove models from its endpoint card later; leave it out for
   a token that may only use them.

Each download is checked against its known size and fingerprint before it is used, and refused
up front when the disk does not have room for it. Everything is kept in this folder: llama.cpp
and the engines in `engines/` and `bin/`, the models in `models/`.

You can also skip step 5: start the server, and download the models from Omnia's endpoint card
(an admin token), once their engines are prepared (step 4).

## Run

`.venv/bin/omnia-infer serve --port 8741` (it serves on `http://127.0.0.1:8741`).

To check it is up, open `http://127.0.0.1:8741/health`: it answers, with no token, with
`"status": "ok"` and the omnia-infer version.

On an M4 Mac the first answer after a start took about 15 seconds, while the model loaded, and
the answers after it about half a second. A spoken answer of a few words took about 2 to 3
seconds to transcribe with `whisper-small.en`. A slower processor takes longer.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8741/v1` |
| API key | your token |
| Text model | `qwen3-1.7b-q4_k_m` |
| Speech model | `whisper-small.en` |

Omnia can also install and run all of this for you, with no terminal: see
[installed from Omnia](from-omnia.md).

## Other models

- `qwen3-4b-instruct-2507-q4_k_m` (about 2.5 GB, needs about 3.3 GB of free memory) answers
  better and more slowly. `models list` says how fast each text model answers on this computer
  ([how fast a model runs here](models.md#how-fast-a-model-runs-here)).
- Speech: `whisper-base.en` is faster and less accurate; `whisper-medium.en` (1.5 GB) is more
  accurate, and takes several seconds per answer on a processor. Models without `.en` understand
  other languages too.

To add one, stop the server, run steps 4 and 5 with its name, start it again, and pick it in
Omnia: the models installed before stay usable too. While the server runs, download models from
Omnia's endpoint card instead. To free the disk a model takes:
`.venv/bin/omnia-infer models remove <model> --part weights`.
