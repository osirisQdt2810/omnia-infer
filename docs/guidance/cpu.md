# Any computer, no GPU

Runs a small text model and a speech-recognition model on the processor. It is slower than a GPU,
but works on any Mac or Linux computer. On Windows, follow the [Windows guide](windows.md)
instead.

**You need:** macOS or Linux, Python 3.10 or newer, and about 3 GB of free disk. omnia-infer
downloads llama.cpp and the models itself: you do not need to install them.

## Set up

1. Install: `scripts/install.sh cpu`
2. See what this computer can run, and which models it recommends:
   `.venv/bin/omnia-infer capabilities`
3. Write the config for the processor, with the recommended text and speech models, served on
   port 8741:
   `.venv/bin/omnia-infer init --mode cpu --text qwen3-1.7b-q4_k_m --stt whisper-small.en --port 8741`
4. Download llama.cpp's server (under 25 MB): `.venv/bin/omnia-infer engines fetch llamacpp --backend cpu`
5. Download the models (about 1.1 GB and 0.5 GB):
   `.venv/bin/omnia-infer models fetch qwen3-1.7b-q4_k_m`, then
   `.venv/bin/omnia-infer models fetch whisper-small.en`
6. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-computer --admin`.
   `--admin` lets Omnia change the models from its endpoint card later; leave it out for a token
   that may only use them.

Each download is checked against its known size and fingerprint before it is used, and refused
up front when the disk does not have room for it. They are kept in this folder: llama.cpp in
`bin/`, the models in `.model-cache/`.

You can also start with no model at all (`init --mode cpu --port 8741`, then steps 6 and Run) and
pick the models from Omnia's endpoint card, which downloads them for you.

## Run

`.venv/bin/omnia-infer serve` (it serves on `http://127.0.0.1:8741`).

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
  better and more slowly.
- Speech: `whisper-base.en` is faster and less accurate; `whisper-medium.en` (1.5 GB) is more
  accurate, and takes several seconds per answer on a processor. Models without `.en` understand
  other languages too.

Run steps 3 and 5 again with the new name (step 3 keeps what you leave out), restart, and pick it
in Omnia. `capabilities` lists every model, and marks those not worth running on a processor.
