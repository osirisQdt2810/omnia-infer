# A server you set up from Omnia

Run omnia-infer on a server, and choose its models from Omnia's endpoint card, each on the
processor (CPU) or the GPU, with downloads and progress shown there. The server keeps no hand-written list of
models: it serves what was chosen last, and keeps it across restarts.

Use the [NVIDIA](nvidia.md), [Windows](windows.md) or [CPU](cpu.md) guide first to install
omnia-infer with its speech engine on the server. This guide replaces their "write the config"
steps.

## Set up

1. Write the server's config, with no model yet, on the port you will reach it on:
   `.venv/bin/omnia-infer init --mode gpu --shared --port 8721`
   (use `--mode cpu` on a machine without a GPU). `--shared` is for a machine other people use
   too: omnia-infer then only takes a GPU nobody else is using, and keeps all its models on that
   one GPU, taking turns when they do not fit together.
2. Create an **admin** token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-omnia --admin`.
   Give other people or devices ordinary tokens (without `--admin`): they can use the models, and
   see the choices, but not change them.
3. Run it: `scripts/run.sh` (or `.venv/bin/omnia-infer serve`). As a background service, follow
   the NVIDIA guide's [Run](nvidia.md#run) section, leaving `OMNIA_INFER_CONFIG` out of
   `deploy/omnia-infer.env`: it then serves the config `init` wrote in this folder.

Run it without `--mode`: each model's mode is in its config, and Omnia changes it there.

## Reach it privately

An admin token can make the server download several gigabytes and replace its models, so keep it
off the public internet:

- **Tailscale** (or another private network): install it on the server and on the computer that
  runs Anki, and use the server's Tailscale address. omnia-infer must then listen on that address:
  set `host` under `[server]` in `config.toml` to it, and restart.
- **An SSH tunnel**: on the computer that runs Anki, `ssh -N -L 8721:127.0.0.1:8721 <you>@<server>`,
  and use `http://127.0.0.1:8721/v1`.

A public tunnel such as ngrok ([use it from other computers](remote-access.md)) is fine for
ordinary tokens. Avoid giving an admin token to an address anyone can reach.

## Use it in Omnia

Add an endpoint with the server's address (`http://<address>:8721/v1`) and the admin token. Its
card in Keys then has one row per kind of model (text, speech recognition): a model, and **CPU**
or **GPU** for it. Each mode has its own list, the recommended models first, then the ones that
also run there but are slow or may not fit, with their sizes and whether they are already
downloaded. Picking one downloads what it needs and starts it; Cancel stops the download and
keeps what was there.

The models do not have to share a mode. On a GPU server, a large text model on the GPU and speech
recognition on the processor run side by side: the speech model then takes none of the GPU's
memory and never waits for its turn there. **Stop GPU now** and the auto-stop time on the card act
on the models on the GPU only; a model on the processor keeps serving.

With an ordinary token, the card shows the choices but cannot change them.

### Long prompts

Each text model is set up with room for long prompts: 8192 tokens for the Qwen models and for
each of Gemma's two parallel requests. A request longer than that is refused with a message that
says how long it was and how much the model holds. To give a model more room, raise `ctx_size`
under its `[models.options]` in `config.toml` and restart omnia-infer: it then needs more memory,
and later changes from Omnia keep the larger value.

## When a mode is not supported

`.venv/bin/omnia-infer capabilities` says, for each mode, whether this machine can run it, and if
not, why. omnia-infer does not try another way on its own: when the machine lacks what a mode
needs, that mode is reported as not supported, with the reason, and nothing is downloaded for
it. Omnia shows the same reason on the endpoint card.

| It says | What it means, and what to do |
|---|---|
| `no_gpu` | No GPU was found. Use the processor (`--mode cpu`). |
| `driver_missing` | A GPU is there but its driver is not. Install the driver from the GPU's maker. |
| `driver_too_old` | The NVIDIA driver is older than the CUDA build needs (it names both versions). Update the driver. The GPU is not used through Vulkan instead. |
| `glibc_too_old` | This Linux is older than llama.cpp's prebuilt build needs (see below). |
| `engine_unusable` | The llama-server you set for this server is missing or not executable (see below). |
| `no_build` | No prebuilt llama.cpp build exists for this system, processor or GPU. |

### Linux distributions older than the prebuilt builds

omnia-infer downloads llama.cpp's prebuilt `llama-server` for the mode you choose. Those builds
are made on recent Ubuntu releases, and need a C library (glibc) and C++ library at least as new
as the one they were built on. The CUDA build for NVIDIA GPUs needs glibc 2.38, which Ubuntu 24.04
has and Ubuntu 22.04 (glibc 2.35) does not; the processor and Vulkan builds also run on 22.04.

On an older distribution the GPU mode is then reported as `glibc_too_old`, with this machine's
version and the one the build needs, and choosing it from Omnia is refused before anything is
downloaded. Either upgrade the distribution, or use a llama-server you built yourself on this
machine (next section). Speech recognition does not use llama.cpp and is not affected.

### Using your own llama-server

A llama-server you built on the server runs against its own libraries, so it works whatever the
distribution. Build it for the GPU the mode uses (with CUDA for an NVIDIA GPU, as in
[change or add models](models.md), the Gemma example): one built without it runs every model on
the processor, even in GPU mode. Then tell omnia-infer to use it:

```
.venv/bin/omnia-infer init --llamacpp-binary bin/llama-server
```

`init` runs it once to check it starts, and refuses it with the reason when it does not (for
example a library it cannot find). Your mode and models are kept. From then on every text model
runs on it, no prebuilt build is downloaded, and later changes from Omnia keep it. Restart
omnia-infer afterwards. `capabilities` then shows the engine as `local`, with its path and the
GPU backend it was built for.

To go back to the prebuilt builds: `.venv/bin/omnia-infer init --llamacpp-binary ""`.

If a model fails to start, the reason Omnia shows ends with the last lines the engine printed
(such as a missing library), and its full log is in `state/logs/` on the server.

## Moving from a hand-written config

A server that ran `configs/<name>.toml` keeps working as it was: Omnia shows its models but cannot
change them ("set in its config file"). To move it to this setup, stop it, run the steps above
in the same folder (its tokens and downloads stay), point the service at the folder instead of the
config, and start it again. Models served by other engines (vLLM, an image model) can stay in a
hand-written config served by a second omnia-infer on another port.
