# A server you set up from Omnia

Run omnia-infer on a server, and choose its models and its mode (processor or GPU) from Omnia's
endpoint card, with downloads and progress shown there. The server keeps no hand-written list of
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

Run it without `--mode`: the mode is in its config, and Omnia changes it there.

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
card in Keys then shows **Models & mode**: the processor or the GPU, a text model and a speech
model. Each list puts the recommended models first, then the ones that also run there but are
slow or may not fit, with their sizes and whether they are already downloaded. Picking one
downloads what it needs and starts it; Cancel stops the download and keeps what was there.

With an ordinary token, the card shows the choices but cannot change them.

## Moving from a hand-written config

A server that ran `configs/<name>.toml` keeps working as it was: Omnia shows its models but cannot
change them ("set in its config file"). To move it to this setup, stop it, run the steps above
in the same folder (its tokens and downloads stay), point the service at the folder instead of the
config, and start it again. Models served by other engines (vLLM, an image model) can stay in a
hand-written config served by a second omnia-infer on another port.
