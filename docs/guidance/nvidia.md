# Linux with an NVIDIA GPU

Runs a 14B text model and an image model on one 24 GB GPU, with speech recognition beside them.
Each model starts when it is first asked for and stops after 30 minutes without requests, handing
the GPU back.

Anyone with an account on the same machine can reach the models directly, without a token, so use
a machine whose other users you trust.

**You need:** Linux, an NVIDIA GPU with at least 24 GB, a driver for CUDA 12.6 or newer, Python
3.10 or newer, and about 25 GB of free disk (the models take about 18 GB). omnia-infer installs
each engine (vLLM, diffusers, the speech engine) in an environment of its own, and the Python it
needs if this machine has none.

## Set up

1. Install: `scripts/server/install.sh`
2. Create the server's home in this folder: `.venv/bin/omnia-infer init`
3. See the GPUs it can use: `.venv/bin/omnia-infer devices`, and what it can run on them:
   `.venv/bin/omnia-infer models list`. Models share the GPU another model is already on, and
   use only one GPU unless you allow more
   ([how models share the GPUs](models.md#how-models-share-the-gpus)).
4. Prepare the engines (this takes a while: vLLM and diffusers are several gigabytes each):
   `.venv/bin/omnia-infer models prepare qwen2.5-14b-instruct --mode gpu`, then
   `.venv/bin/omnia-infer models prepare sdxl-turbo --mode gpu`, then
   `.venv/bin/omnia-infer models prepare whisper-small.en --mode cpu`
5. Download the models:
   `.venv/bin/omnia-infer models fetch qwen2.5-14b-instruct --mode gpu`, then
   `.venv/bin/omnia-infer models fetch sdxl-turbo --mode gpu`, then
   `.venv/bin/omnia-infer models fetch whisper-small.en --mode cpu`.
   Each is then installed, and loads on the first request that asks for it.
6. Create a token for each person or device, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue <name>`. Add `--admin` to the one Omnia uses to download
   and remove models from its endpoint card.

## Run

To try it: `scripts/server/run.sh` (it serves on `http://127.0.0.1:8721`; `/health` there answers, with
no token, with `"status": "ok"` and the omnia-infer version).

To keep it running in the background and start it with the machine:

1. `cp deploy/omnia-infer.env.example deploy/omnia-infer.env`. This file names the folder it
   serves (`OMNIA_INFER_HOME`); leave it out to serve this one.
2. `ln -s "$PWD/deploy/systemd/omnia-infer.service" ~/.config/systemd/user/`
3. `systemctl --user daemon-reload`, then `systemctl --user enable --now omnia-infer`

The service expects this folder at `~/workspaces/omnia-infer`. If it is somewhere else, change the
paths in `deploy/systemd/omnia-infer.service`. To keep it running after you log out, your user
needs lingering turned on (`loginctl enable-linger`, which may need an administrator).

`models prepare` and `models fetch` refuse while the server runs: download models from Omnia's
endpoint card then, or stop the service first.

## Use it in Omnia

The server listens on this machine only. To reach it from the computer that runs Anki, publish
it first ([use it from other computers](remote-access.md)). Then add an endpoint in Omnia
([where](https://github.com/osirisQdt2810/omnia/blob/main/docs/guidance/local-server/README.md))
with:

| Field | Value |
|---|---|
| Base URL | `https://<your-address>/v1` |
| API key | your token |
| Text model | `qwen2.5-14b-instruct` |
| Image model | `sdxl-turbo` |
| Speech model | `whisper-small.en` |

These are measured timings. After a pause, the first text answer takes about 1.5 minutes while the
model loads, and the answers after it about half a second. The first image takes about
25 seconds, and the next ones about 7.

vLLM asks for no more of the GPU than is free on it when it starts, less 2 GiB of headroom. A GPU
another user computes on is never used (see [other settings](models.md#other-settings) to share
them instead). When the GPU another model holds lacks the room, or every GPU is in use by another
user, a request is answered `engine_busy` or `gpu_unavailable` (Omnia says the GPU is busy); it
works again once a GPU frees up.

In `nvidia-smi`, the text model shows as `VLLM::EngineCore`, the image model as
`omnia-infer: image` and the speech model as `omnia-infer: speech`, with no file paths.

## Other models, and choosing them from Omnia

The text model can also run on llama.cpp's CUDA build (`qwen3-4b-instruct-2507-q4_k_m`, or
`gemma-4-26b-a4b-it`), which needs a driver for CUDA 12.4 or newer; see
[change or add models](models.md). To have Omnia download the models, for the GPU or the
processor, see [a server you set up from Omnia](managed-server.md).
