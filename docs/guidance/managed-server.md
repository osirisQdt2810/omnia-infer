# A server you set up from Omnia

Run omnia-infer on a server, and install its models from Omnia's endpoint card, each for the
processor (CPU) or the GPU, with downloads and progress shown there. The server keeps no
hand-written list of models: every model installed on it can be used, and each one loads when a
request first asks for it.

Use the [NVIDIA](nvidia.md), [Windows](windows.md) or [CPU](cpu.md) guide first to install
omnia-infer on the server. This guide replaces their steps that prepare and download models.

## Set up

1. Create the server's home, with no model yet: `.venv/bin/omnia-infer init`
2. Create an **admin** token for Omnia, and copy it now, because it is shown only once:
   `.venv/bin/omnia-infer token issue my-omnia --admin`.
   Give other people or devices ordinary tokens (without `--admin`): they can use the installed
   models, but not download or remove any. `token revoke <name>` cuts one off.
3. Run it: `scripts/server/run.sh` (it serves on port 8721; or `.venv/bin/omnia-infer serve --port <port>`).
   As a background service, follow the NVIDIA guide's [Run](nvidia.md#run) section;
   `deploy/omnia-infer.env` names the folder it serves (`OMNIA_INFER_HOME`), or nothing for this
   one.

`http://<address>:8721/health` answers, with no token, with `"status": "ok"` and the omnia-infer
version: Omnia reads it to say when a server is too old for it.

Each request says whether it wants its model on the processor or the GPU, and Omnia says so for
every request it sends ([the processor or the GPU, per request](models.md#the-processor-or-the-gpu-per-request)).
Programs other than Omnia install models through the admin API (`/admin/*`; its contract is
[docs/openapi.json](../openapi.json)) with an admin token.

## Reach it privately

An admin token can make the server download several gigabytes and remove its models, so keep it
off the public internet:

- **Tailscale** (or another private network): install it on the server and on the computer that
  runs Anki, and use the server's Tailscale address. omnia-infer must then listen on that address:
  `.venv/bin/omnia-infer serve --host <tailscale-address> --port 8721`.
- **An SSH tunnel**: on the computer that runs Anki, `ssh -N -L 8721:127.0.0.1:8721 <you>@<server>`,
  and use `http://127.0.0.1:8721/v1`.

A public tunnel such as ngrok ([use it from other computers](remote-access.md)) is fine for
ordinary tokens. Avoid giving an admin token to an address anyone can reach.

## Use it in Omnia

Add an endpoint with the server's address (`http://<address>:8721/v1`) and the admin token. Its
card in Keys then has one row per kind of model (text, speech recognition): **CPU** or **GPU**,
and a list of every model the server can run in that mode, the recommended ones first, then the
ones that also run there but are slow or may not fit. Each says **Installed** or **Download**,
with its size. Choosing one to download and saving downloads it, with progress; Cancel stops the
download and keeps what was there. The 🗑 on an installed model's row removes it, for both modes:
the confirmation says how much disk it frees and where Omnia uses it, and those places go back to
Omnia's default.

Every installed model can be used, and they do not have to share a mode. On a GPU server, a large
text model on the GPU and speech recognition on the processor run side by side: the speech model
then takes none of the GPU's memory and never waits for its turn there (on a Mac, speech
recognition in GPU mode runs on the Mac's GPU and takes its share of the memory). Several models
also share the GPU while they fit; how they take turns when they do not is in
[how models share the GPUs](models.md#how-models-share-the-gpus). The first request for a model
is slower while it loads. **Stop GPU now** and the auto-stop time on the card act on the models on
the GPU only; a model on the processor keeps running.

With an ordinary token, the card lists only the installed models, with no Download or 🗑.

### Long prompts

Each text model is set up with room for long prompts: 8192 tokens for the Qwen models and for
each of Gemma's two parallel requests. A request longer than that is refused with a message that
says how long it was and how much the model holds.

Each model says how much one request may hold: `GET /v1/models` lists it as `context_tokens`
(the prompt and the answer together; 0 for speech, voice, image and embedding models), and
`max_output_tokens` (0: no limit on the answer beyond that). Omnia sizes its answers from it. A
request longer than that is still sent to the model, which refuses it as above.

To give a text model more room (or less), add a table for it to the server's `config.toml`, by
the model's id, and restart omnia-infer:

```toml
[context."qwen3-4b-instruct-2507-q4_k_m"]
ctx_size = 32768        # tokens for the whole server process
parallel = 1            # requests at once; each gets ctx_size / parallel
kv_cache_type = "q8_0"  # how the model's memory of the prompt is stored: f16 (default), q8_0, q4_0
```

Each setting is optional: one left out keeps the model's own. `OMNIA_INFER_CTX_SIZE=32768` sets
`ctx_size` for every text model that does not set its own. `GET /v1/models` then reports the new
`context_tokens`, and `GET /admin/models` shows each mode's `ctx_size`, `parallel` and
`kv_cache_type`.

What each choice costs:

| Change | GPU memory | Speed |
|---|---|---|
| A larger `ctx_size` | Grows with it. In f16, Qwen3 4B's memory of the prompt takes 4.5 GiB at 32768 tokens (1.1 GiB at its own 8192); Gemma 4 26B, which keeps most of its layers' memory only for the last 1024 tokens, takes 2.8 GiB for each request of 131072 tokens | A long prompt takes longer to read before the answer starts; short prompts are as fast as before |
| A larger `parallel` | The same: the window is shared out, so each request gets `ctx_size / parallel` | Several requests are answered at once, each a little more slowly; nobody waits for the request before theirs |
| `kv_cache_type = "q8_0"` | About half of f16 | Almost the same; answers are practically unchanged |
| `kv_cache_type = "q4_0"` | About a quarter of f16 | Almost the same; answers to long prompts may get worse. Not available for models served by vLLM |

The memory a model needs, and so where it may load and what makes way for it, includes this:
a window that does not fit on the GPU is not loaded there, and the same window in `q8_0` may be.
A setting the model cannot run stops omnia-infer at start with a message that names it: a window
longer per request than the model was trained on, `parallel` below 1, or a cache type vLLM has
no equivalent for. A setting the model's engine does not use at all is ignored instead: MLX uses
none of the three, and vllm-metal always stores its cache in f16, so it ignores `q8_0` and
`q4_0`. omnia-infer still starts, logs one warning naming the model, the engine and the ignored
settings, and lists the same warning under `warnings` in `GET /admin/status`. Remove the table
(or the setting) to clear it. A value that is not a setting at all (a `kv_cache_type` other than
`f16`, `q8_0` or `q4_0`, a `parallel` that is not a whole number, an unknown key) still stops
omnia-infer at start, whatever the engine. For models served by vLLM, `ctx_size` is the window of each request
(`parallel` is how many it answers at once), and `q8_0` is its `fp8` cache.

### More than one copy of a model

On a server with several GPUs and many people asking one model at once, that model can run as
more than one copy, each on its own GPU. Each request then goes to the copy most likely to answer
it fastest (see [How requests are spread](#how-requests-are-spread)).

Two settings in the server's `config.toml` turn it on; restart omnia-infer after the change:

```toml
[devices]
max_gpus = 2            # GPUs the server may use at once (or OMNIA_INFER_MAX_GPUS=2)

[replicas."qwen2.5-14b-instruct"]
max = 2                 # copies of this model that may run at once
```

A second copy starts by itself once every copy has been full for about 10 seconds, on a GPU
nobody uses; nothing else is unloaded for it. How many requests one copy takes before it counts
as full is its `parallel` (see [Long prompts](#long-prompts)): for vLLM models 256 unless you set
it, for llama.cpp models the number of parallel requests.

To see the copies, open `GET /admin/status` with your token: each model lists its
`replicas`, with the GPU each runs on and the requests it has under way. With an admin token
each copy also shows the command it was started with (keys and tokens are shown as `***`); any
other token sees that list empty, as it names the server's own folders.

**Watch out:** with `max_gpus = 1` (the default) a second copy never starts, whatever `max`
says. Each copy takes a whole GPU's worth of memory for a vLLM model.

#### How requests are spread

With more than one copy allowed, omnia-infer chooses a copy for each request:

- **The start of the prompt.** A copy that holds a prompt's start in its cache (the same long
  system prompt, the same earlier turns) answers sooner. omnia-infer remembers which start it
  sent where, or, for vLLM models when you turn it on (below), asks the copies what their caches
  hold, so it also knows what they have dropped. It never keeps the text itself.
- **The conversation.** A request that names its conversation, with an `X-Session-Id` header or
  the OpenAI `user` field, goes back to the copy that answered its last turn, for 10 minutes.
- **How busy each copy is.** Both are weighed against the requests each copy has under way. A
  copy that is full never takes a request while another has room, and no copy gets more than a
  few requests ahead of the least busy one.

A model with one copy (every desktop, and Omnia's own server) is not affected.

To change how a model's requests are spread, add a `[routing]` table to `config.toml`; restart
omnia-infer after the change. Its settings apply to every model; a `[routing."<model id>"]` table
changes them for one model, setting by setting:

```toml
[routing]
filters = ["free_slot", "balanced"]          # the default
scorers = { prefix = 2.0, session = 1.0, load = 1.0 }
picker = "max_score"                         # or "round_robin"
saturation = "shadow"                        # "off", "shadow" or "enforce"
saturation_waiting = 8

[routing."qwen2.5-14b-instruct"]
filters = []
scorers = { load = 1.0 }
```

- `filters` drop the copies a request should not go to: `free_slot` (not a full copy while
  another has room) and `balanced` (not a copy too far ahead of the least busy one).
- `scorers` say what counts, and how much: `prefix` (the start of the prompt), `session` (the
  conversation), `load` (the requests under way) and `kv_room` (how much of a copy's cache is
  free; vLLM models only, off unless you give it a weight, such as `kv_room = 0.5`). A weight
  of 0 turns one off.
- `picker` chooses: `max_score` takes the best-scored copy; `round_robin` takes each copy in
  turn and ignores the scores.
- The `[routing."qwen2.5-14b-instruct"]` table above goes back to the behaviour before 0.12:
  each request to the copy with the fewest requests under way.
- Whatever the settings, a request never goes to a copy whose waiting line is full while
  another copy's line has room: it is turned away (`503`, `queue_full`) only when every copy's
  line is full.

When **every** copy of a model has `saturation_waiting` requests (8 unless set) waiting for a
free slot, the model is saturated. With `saturation = "shadow"` (the default), omnia-infer only
counts it (`omnia_infer_router_saturated_total`, see [Watching and measuring it](monitoring.md))
and writes it in its log, at most once a minute. With `saturation = "enforce"`, it answers new
requests at once with `429` and the code `queue_full`, instead of letting them wait.

A setting omnia-infer cannot run (an unknown name, a negative weight, a misspelt setting) stops
it at start with a message that names it.

For a vLLM model with more than one copy, omnia-infer can ask the copies what their caches hold
instead of remembering where each start was sent. It helps most when many long prompts share
their starts and the copies' memory is too small to keep them all. It is off unless you turn it on:

```toml
[engines.vllm]
kv_events = true
```

To know which blocks of a prompt a copy holds, omnia-infer needs the prompt's tokens. It reads
them itself, with the model's own tokenizer and chat template, when it is installed with its
tokenizer extra: `scripts/server/install.sh` does that; an older install takes it with `.venv/bin/pip
install -e ".[kv]"` in the omnia-infer folder. Then it finds the tokenizer next to the model's
weights (or in the Hugging Face cache for a model you named by its repository) and measures each
prompt in a few processes of its own, in well under a millisecond for a prompt it has seen the start
of. Without the extra, or when the files are not on the server, each copy measures its prompts
instead, which adds about 20 ms to every request; the log says which way each model is measured when
it starts. To measure with the copies anyway, set `local_tokenizer = false` in the same
`[engines.vllm]` table.

Where the `omnia-infer-kv` package is installed too (it comes with the tokenizer extra on Mac
(Apple silicon), Linux (x86_64) and Windows (x86_64) servers), omnia-infer
keeps its record of what each copy holds in fast native code; elsewhere the same record runs in
Python and routes every request the same way, a little slower. The log says which one runs when
the server starts, and so does `/metrics` (`omnia_infer_kv_implementation_info`).

`overlap_credit` (in `[routing]`, from more than 0 up to 1, 1 unless set) is how much a copy
that already holds the whole prompt is worth, counted in requests under way; it is used only
when you give the `kv_overlap` scorer a weight:

```toml
[routing]
scorers = { prefix = 2.0, session = 1.0, load = 1.0, kv_overlap = 2.0 }
overlap_credit = 1.0
```

A vLLM model can also keep part of its cache in the server's memory instead of dropping it,
which helps when many long prompts share their starts: set `kv_cpu_gib` (GiB of memory for each
copy) in the same table. A copy does not start when the server has less memory free than that.

**Watch out:** the cache is shared by everyone who uses the server: one client's long prompt
can make another client's identical start answer faster. Nothing of the text is shown to
anyone, but the speed-up itself can be noticed. The same holds for omnia-infer's own memory of
prompt starts: it is kept per model, not per client.

**Watch out:** the tokenizer files must be on the machine omnia-infer itself runs on. A model
served only by another machine's process (see [A second GPU machine](#a-second-gpu-machine)) is
measured by its copies unless the same files are there too. If omnia-infer ever finds its own
measurement differs from a copy's, it says so once in its log and lets the copies measure that
model from then on.

**Watch out:** turn `enforce` on only after watching the `shadow` counts on real traffic. With
it on, a client gets `429` (try again after the `Retry-After` seconds) while every copy is busy;
Omnia shows it as "too many requests waiting".

### One process per GPU

On a server with several GPUs, omnia-infer can run each GPU's models under a process of its own,
plus one for the processor's: start it with `--agents per-gpu`.

```
.venv/bin/omnia-infer serve --port 8721 --agents per-gpu
```

Nothing else changes for Omnia or any other client: the same address, the same tokens, the same
models, loaded and unloaded the same way. What changes is what happens when something goes
wrong on one GPU:

- **A GPU's process dies, or stops answering for 5 seconds.** Its models start again on another
  GPU at once (within those 5 seconds; at once when the process is seen to end). Requests that
  were waiting for those models are sent again, not failed; only the requests the dead process's
  models were answering at that moment are lost, and the client gets an error for them.
  omnia-infer then starts that GPU's process again, and the GPU is used again.
- **A GPU's process is stuck (alive but silent).** After 15 seconds it is stopped and started
  again.

To use only some of the GPUs, name them, in either mode (indices as `nvidia-smi` shows them):

```
.venv/bin/omnia-infer serve --port 8721 --agents per-gpu --gpus 0,2
```

`--gpus` alone (without `--agents`) works too: the one omnia-infer process then uses only those
GPUs. A GPU number this machine does not have stops omnia-infer at start, with a message that
names it.

To see the processes: `GET /metrics` with a token shows how many are running and how many were
lost, and why (see [Watching and measuring it](monitoring.md)). Each one writes its own log next
to omnia-infer's (`state/logs/agent-<gpu>.log` in the server's home).

**Watch out:**

- The GPU limit still applies: with `max_gpus = 1` (the default), a model moved off a lost GPU
  can only go where the server's other models already run, or wait for room there. Set
  `[devices] max_gpus` to the number of GPUs it may use, so a model can move to a free one.
- In the first seconds after a start, before the GPUs' processes are up, a request answers
  `503` with the code `engine_busy`: try again after the `Retry-After` seconds.
- Stopping omnia-infer stops every GPU's process and its models. On Windows a forced stop (from
  Task Manager) ends them at once as well.

### Use more CPU cores

omnia-infer answers every request in one process by default, and one process uses one processor
core. When many clients send many short requests at once (a class, a script, a busy shared
server), that core can become the limit before the GPUs do: requests start to wait in
omnia-infer itself, and its process sits at 100% of one core while the GPUs have room. Then let
it answer requests in several processes at once, its **gateway workers**:

```
.venv/bin/omnia-infer serve --port 8721 --workers 4
```

or, to keep it, in `config.toml` in the server's home:

```
[gateway]
workers = 4
```

Nothing else changes for Omnia or any other client: the same address, the same tokens, the same
models, the same answers and errors. The main omnia-infer process still decides which copy of a
model takes each request, who waits and who is refused, so tenants' fair shares and quotas
hold across all the workers exactly as in one process. It works with `--agents per-gpu` and on
a second GPU machine too. Pick at most one worker per spare core: omnia-infer warns at start
when you ask for more workers than the machine has cores less one. Long generations on a few
clients gain nothing: there the GPU is the limit, and one process is enough.

**The faster worker (since 1.1).** The workers above are omnia-infer's own Python processes.
omnia-infer also ships a native worker that does the same job with a fraction of the CPU: each
one answers several times as many short requests as a Python worker, so on a busy server the
main process, not the workers, becomes the limit. Turn it on next to `workers`:

```
[gateway]
workers = 4
worker = "go"
```

At the next start omnia-infer downloads this version's release kit for this machine (one zip of
about 8 MB, once), takes the worker out of it (checked against the copy the release was built from)
and keeps both in the server's home under `bin/native/<version>/`. Clients see no difference: the
same answers, errors, tokens and limits. It is built for macOS on Apple silicon, Linux on x86-64
and Windows on x86-64; elsewhere, or when the download fails, omnia-infer says why at start and
runs the Python workers instead. On a machine with no internet, see [A server with no
internet](#a-server-with-no-internet). To go back, remove the `worker` line (or set it to
`"python"`) and restart. To choose for one run without editing `config.toml`, start the server with
the environment variable `OMNIA_INFER_GATEWAY_WORKER` set to `go` or `python`: it wins over the
`worker` line (any other value is ignored). It helps where many clients send many short requests at
once; with one worker (`workers = 1`) there is nothing to replace, and omnia-infer says so at
start.

What to watch: `GET /metrics` (see [Watching and measuring it](monitoring.md)) shows how many
workers are ready, how often one was started again, the CPU each process used and how many
requests each one took; if one worker takes far more than the others, see the imbalance check
there.

**Watch out:**

- **The wrong-token lockout counts per worker.** A client that keeps sending a wrong token is
  locked out by the worker it reaches; a client that opens new connections may reach another
  worker and get a few more tries before that one locks it out too.
- **A worker that crashes drops only its own connections.** Requests it was answering fail for
  their clients; every other worker keeps serving, and omnia-infer starts the crashed one again
  (after 1 second, then longer if it keeps crashing, up to 30 seconds).
- **To replace the workers without a restart,** send `POST /admin/gateway/recycle` with an admin
  token: they are replaced one at a time, each new one taking connections before the one it
  replaces stops, so no request fails (on Windows all at once, below)
  ([upgrading](upgrading.md#a-server-with-gateway-workers)).
- **A client that keeps one connection stays on one worker.** A few heavy clients that each hold
  a single connection can leave the workers uneven; many clients spread out evenly.
- **On Windows, one Python worker takes the connections.** Windows lets only one Python worker
  accept on the shared port, so more Python workers add no speed there: the others stand by. The
  native worker (`worker = "go"`) does not have that limit: every one takes connections. When a worker crashes or
  is stopped from Task Manager, omnia-infer opens its port again and starts every worker anew
  (since 1.0; before, nothing took connections until a restart). The requests being answered
  finish; connections waiting at that moment are reset, and new ones wait a second or two.
- **Leave it at 1 on a desktop.** Omnia on your own computer sends a few requests at a time: one
  process is the fastest there, and it is what Omnia starts.

### A second GPU machine

omnia-infer can run models on the GPUs of other machines too. The server you set up (the
gateway) stays the one address Omnia and every client use; each other machine runs an
omnia-infer agent that joins it, and the gateway places models on that machine's GPUs as on its
own. The machines must reach each other on your network (a LAN or a VPN), run the same
operating system, GPU family and omnia-infer version (the same minor version, such as `1.2.x`; the
patch may differ, so the machines can be upgraded one at a time: [upgrading](upgrading.md)).

1. **Make certificates.** The machines talk over TLS. Make a small certificate authority once,
   and a certificate for each machine (the gateway and every other one), named by the address
   the others reach it by:

   ```
   openssl req -x509 -newkey rsa:3072 -nodes -days 3650 -subj "/CN=omnia-infer CA" \
     -keyout cluster-ca.key -out cluster-ca.pem
   openssl req -newkey rsa:3072 -nodes -subj "/CN=gpu-b.example" \
     -keyout gpu-b.key -out gpu-b.csr
   printf "subjectAltName=DNS:gpu-b.example\n" > gpu-b.ext
   openssl x509 -req -in gpu-b.csr -CA cluster-ca.pem -CAkey cluster-ca.key -CAcreateserial \
     -days 825 -out gpu-b.pem -extfile gpu-b.ext
   ```

   Do the same for the gateway (`gw.example`). Use `IP:192.0.2.10` in place of `DNS:...` for a
   machine reached by its address. Keep `cluster-ca.key` off the machines; copy
   `cluster-ca.pem` to every one.
2. **Let machines join the gateway.** In the gateway's `config.toml`:

   ```toml
   [nodes]
   listen = "0.0.0.0:8723"          # where the other machines join
   tls_cert = "/path/to/gw.pem"
   tls_key = "/path/to/gw.key"
   ca = "/path/to/cluster-ca.pem"   # checks the other machines' certificates
   ```

   Then start the gateway with `--agents per-gpu` (its own GPUs and the other machines') or
   `--agents none` (only the other machines'). Issue each machine a token of its own, named
   after it: `.venv/bin/omnia-infer token issue gpu-b --node`. It is shown once.
3. **Install models on the machine.** On the other machine, install omnia-infer the same way,
   then prepare the engines and fetch the models it is to run there, as on the gateway
   ([change or add models](models.md)): a model goes only to a machine that has its engine and
   its weights.
4. **Start its agent.** Put the token in a file only you can read (`chmod 600`), then:

   ```
   .venv/bin/omnia-infer agent --coordinator https://gw.example:8723 --agent-id gpu-b \
     --slice nvidia --slice cpu --data-listen 0.0.0.0:8724 --data-url https://gpu-b.example:8724 \
     --tls-cert gpu-b.pem --tls-key gpu-b.key --ca cluster-ca.pem --token-file gpu-b.token
   ```

   `--device 0 --device 1` keeps it to some GPUs. Run it as a service that starts it again and,
   when it stops, stops every model it started: with systemd, `Restart=always` and
   `KillMode=mixed` in its unit, the token in `--token-file` (or in `OMNIA_INFER_AGENT_SECRET`
   from an `EnvironmentFile`). `mixed` asks only the agent to stop, so its models keep
   answering while it drains, and still ends anything of the unit left running once it has
   stopped (or `TimeoutStopSec` has passed). Stopping the agent drains the machine first: the
   gateway sends it nothing new, moves its models' requests to another machine, and the agent
   stops its models once they are answered, after at most 2 minutes (`--drain-seconds`; set
   the unit's `TimeoutStopSec` above it, for example 150). (`KillMode=control-group` would
   stop the models at once, along with the agent.)
5. **Check it.** `GET /admin/nodes` with an admin token lists each machine: `live`, its GPUs,
   the models it runs and the ones it holds. In `/admin/status` a model on that machine shows
   its GPU as `gpu-b/nvidia:0`.
6. **Change or cut off a token.** `.venv/bin/omnia-infer token rotate gpu-b --node` gives a new
   one and keeps the old one working for 10 minutes (`--grace-minutes`): write the new one into
   the machine's token file, and its agent picks it up by itself. `token revoke gpu-b --node`
   cuts the machine off: its agent stops its models and ends.

`[devices] max_gpus` counts the GPUs in use on every machine together: set it to how many the
gateway may hold in all. When a machine stops answering for 5 seconds (`[nodes] lease_seconds`),
or its address cannot be reached three times in a row, its models start again on another
machine that holds them; requests not yet sent there are sent again, only the ones it was
answering are lost. A machine that cannot reach its gateway stops its models after 15 seconds and
keeps trying to join again.

**When it looks wrong:**

- **The machine never shows in `/admin/nodes`.** Look at its agent's output. `403` names the
  reason: a token of another name than `--agent-id`, another omnia-infer version, or another
  operating system or GPU family. `401` is a wrong or revoked token. A certificate error means
  `--ca` is not the authority that signed the gateway's certificate, or the certificate does not
  name the address in `--coordinator`.
- **It shows, then `lost` as `unreachable`.** The gateway cannot open the machine's
  `--data-url`: a firewall, a wrong address, or a certificate that does not name it, or that
  `[nodes] ca` did not sign.
- **A model never goes to that machine.** The machine does not hold it: prepare its engine and
  fetch it there (`/admin/nodes` lists what it holds). Models of your own (`[[models]]`) and a
  llama-server of your own run only on the gateway.
- **`503 engine_busy` for a model only another machine holds.** `max_gpus` is reached by models
  on other machines: raise it, or wait for one of them to go idle.

## A server with no internet

Each release page has one kit per platform, named like `omnia-infer-<version>-linux-x86_64.zip`
(also `macos-arm64` and `windows-x86_64`), and a `SHA256SUMS` file to check it against. A kit holds
omnia-infer itself and that platform's native parts: the faster worker and the add-ons some
models use. It does not hold the engines' own packages or any model.

- **Install omnia-infer from it:** copy the kit to the server, unpack it with
  `python3 -m zipfile -e omnia-infer-<version>-<os>-<arch>.zip kit`, then
  `.venv/bin/pip install kit/wheels/omnia_infer-<version>-py3-none-any.whl`. pip still needs
  omnia-infer's own dependencies, from your package index or a folder of their wheels
  (`--no-index --find-links <folder>`).
- **Let it use the kit:** put the zip, as it is, in a folder and name that folder in the
  `OMNIA_INFER_ARTIFACTS_DIR` environment variable before starting the server. omnia-infer then
  takes the faster worker and the add-ons from it instead of downloading the kit, and checks each
  one as it would a download. A folder holding one of those files on its own works too.

## When a mode is not supported

`.venv/bin/omnia-infer models list` says, for each model and mode, whether this machine can run
it (`available`, `blocked`, `no_build`), and `.venv/bin/omnia-infer engines` says why an engine
cannot run a mode. omnia-infer does not try another way on its own: when the machine lacks what a
mode needs, that mode is reported as not supported, with the reason, and nothing is downloaded
for it. Omnia shows the reason on the endpoint card.

| It says | What it means, and what to do |
|---|---|
| `no_gpu` | No GPU was found. Use the processor (CPU). |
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
version and the one the build needs, and downloading for it from Omnia is refused before anything
is downloaded. Either upgrade the distribution, or use a llama-server you built yourself on this
machine (next section). Speech recognition does not use llama.cpp and is not affected.

### Using your own llama-server

A llama-server you built on the server runs against its own libraries, so it works whatever the
distribution. Build it for the GPU the mode uses (with CUDA for an NVIDIA GPU, as in
[change or add models](models.md), the Gemma example): one built without it runs every model on
the processor, even in GPU mode. Then tell omnia-infer to use it:

```
.venv/bin/omnia-infer init --llamacpp-binary bin/llama-server
```

Stop the server first; your installed models are kept. From then on every text model runs on it,
no prebuilt build is downloaded, and later downloads from Omnia keep it. Restart omnia-infer
afterwards.

To go back to the prebuilt builds: `.venv/bin/omnia-infer init --llamacpp-binary ""`.

To free the disk a model or engine takes: `.venv/bin/omnia-infer models remove <model>`
(`--part weights` or `--part env` for one of the two).

If a model fails to start, the reason Omnia shows ends with the last lines the engine printed
(such as a missing library), and its full log is in `state/logs/` on the server.

## Models of your own

A hand-written `[[models]]` list in the folder's `config.toml` is served as written beside the
models installed from Omnia: Omnia shows them but cannot change them ("set in its config file").
See [change or add models](models.md#a-model-of-your-own).

## See also

[Watching and measuring it](monitoring.md): the server's metrics, finding one request in its log,
and how fast each model answers.
