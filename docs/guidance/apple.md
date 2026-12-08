# Mac with Apple Silicon

Runs a small text model on the Mac's own GPU (Metal), for definitions, examples and translations,
and a speech-recognition model on its processor. There is no image model on the Mac yet.

**You need:** a Mac with an M-series chip, Python 3.10 or newer, and about 3 GB of free disk.

## Set up

1. Install: `scripts/install.sh`.
   If your `python3` is older than 3.10, name a newer one: `PYTHON=python3.12 scripts/install.sh`.
2. Create the server's home in this folder: `.venv/bin/omnia-infer init`
3. See what this Mac can run: `.venv/bin/omnia-infer models list`
4. Prepare the engines: the text model on the GPU, the speech model on the processor (Whisper's
   engine has no Mac GPU build):
   `.venv/bin/omnia-infer models prepare qwen3-1.7b-q4_k_m --mode gpu`, then
   `.venv/bin/omnia-infer models prepare whisper-small.en --mode cpu`
5. Download the models (about 1.1 GB and 0.5 GB):
   `.venv/bin/omnia-infer models fetch qwen3-1.7b-q4_k_m --mode gpu`, then
   `.venv/bin/omnia-infer models fetch whisper-small.en --mode cpu`
6. Create a token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-mac --admin`

## Run

`.venv/bin/omnia-infer serve --port 8731`

It serves on `http://127.0.0.1:8731` for as long as the terminal stays open, and Ctrl+C stops it.
`http://127.0.0.1:8731/health` answers, with no token, with `"status": "ok"` and the omnia-infer
version.

A model loads in a few seconds whenever it has been idle, and answers take under a second.
`small.en` transcribes a few words in two to three seconds on an M4 processor.

## Use it in Omnia

Add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8731/v1` |
| API key | your token |
| Text model | `qwen3-1.7b-q4_k_m` (press ↻ Load models and pick it) |
| Speech model | `whisper-small.en` |

On a Mac with 16 GB, `qwen3-4b-instruct-2507-q4_k_m` answers better: prepare and download it the
same way, or download it from Omnia's endpoint card. For other models, see
[change or add models](models.md). Omnia can also install and run all of this for you:
[installed from Omnia](from-omnia.md).
