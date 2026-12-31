# omnia-infer architecture: the flow, and where it is going

> **Status: a design, not a promise.** This is a forward-looking ("pseudo") design, first written
> at 0.8.4, brought up to date at 0.10.1, and updated at **0.12.0** with the conclusions of the
> component research ([research/components-and-languages.md](research/components-and-languages.md)):
> the §8 survey, the concurrency and language policy (§6.13), the roadmap (§7) and decisions D10
> and D16 (§9). This document is the one place decisions live; the research keeps the evidence.
> "The flow" and section 3 say what omnia-infer is today, accurate to the code; the rest is the
> shape it should grow into: a multi-model, multi-node LLM and multimodal serving system in
> miniature. Nothing here is a committed API until a release's CHANGELOG says so. Names of new
> components are working names. "As built" notes and decisions tell what was so at their version;
> since 1.8 they name code where it lies now (D54).
>
> **Since 1.0.0** the surfaces D38 lists are a promise, not a design: the HTTP routes, scopes,
> bodies and error codes, the metric names and labels, the client, the CLI and its exit codes,
> the config keys and public environment variables, the five v1 contracts with both
> `PROCESS.md` files, and their vectors change only additively until a 2.0 (CONTRIBUTING.md,
> "Compatibility promise"). The rest of this document stays a design.

## The flow

The way of one request is the tree of the code: one folder of `src/omnia_infer/` per box, and the
same names here, in the code, in its tests and in its log lines (D54).

```
  client/        an app asks for text, speech, an image, a page read
     |
     v
  gateway/       THE FRONT DOOR   who may ask, how much; sends the request, streams the answer back
     |                                                                       ^
     |  "a place for this request, please"                                   |  the answer comes
     v                                                                       |  straight from the engine
  coordinator/   WHAT RUNS WHERE  queue, GPU, loading, unloading             |
     |    \___ asks router/       WHICH COPY   of the model is the best one  |
     |                                                                       |
     |  "load this model there" (only if it is not running)                  |
     v                                                                       |
  agent/         THE HANDS        starts, watches, stops engine processes    |
     |                            on one machine                             |
     v                                                                       |
  engines/       WHAT ANSWERS     llama.cpp, vLLM, MLX, Whisper, Kokoro -----+

  library/   which models exist, which are installed      core/       what all of them stand on
  bootstrap/ the commands; puts the boxes together        core/contracts/  what the boxes say to each other

  extensions/  our code inside a server that others wrote (today: MLX's)     native/  compiled twins of a few parts
```

| Box | It never |
|---|---|
| `gateway/` | sees a device or a process |
| `coordinator/` | sees a caller's `/v1` request |
| `router/` | sends anything: it says which copy, and why |
| `agent/` | decides what runs: it does what it is told, and tells what it sees |
| `engines/` | knows who asked |

On a desktop, all boxes down to the agent run in one process. On a server the gateway may be several
processes (Python or Go, `[gateway] workers`), and agents may be other processes or other machines
(`--agents per-gpu`, `[nodes]`). The boxes stay the same; only `bootstrap/` puts them together
otherwise. That works because the gateway, the coordinator and the agent never import each other: what
they say to one another is in `core/contracts/`, spoken directly in one process and over a line
between several. So each question one box asks of another is one class to fill, and two classes fill it:

<!-- drawn from the code: meetings -->
```mermaid
flowchart LR
    subgraph here["in the same process"]
        ModelsHere(["<b>ModelsHere</b><br/>gateway/pipeline/stages/resolve.py"])
        QuotaLedger(["<b>QuotaLedger</b><br/>coordinator/quota/ledger.py"])
        PoolAdmission(["<b>PoolAdmission</b><br/>coordinator/admission.py"])
        PoolGrant(["<b>PoolGrant</b><br/>coordinator/replicas/grant.py"])
        RoutePublisher(["<b>RoutePublisher</b><br/>coordinator/publisher.py"])
        LocalAgent(["<b>LocalAgent</b><br/>agent/local/in_process.py"])
        EngineProcess(["<b>EngineProcess</b><br/>agent/processes/engine_process.py"])
    end
    subgraph asked["the question"]
        Models["<b>Models</b><br/>gateway/pipeline/stages/resolve.py<br/>Which model a request means, and whether it can run.<br/><i>to write: ensure, resolve</i>"]
        QuotaSource["<b>QuotaSource</b><br/>core/contracts/quota/source.py<br/>A ledger, however a gateway reaches it.<br/><i>to write: lease</i>"]
        Admission["<b>Admission</b><br/>core/contracts/admission/grant.py<br/>Who gives a request its place, once a replica has room for it.<br/><i>to write: admit, wait_seconds</i>"]
        Grant["<b>Grant</b><br/>core/contracts/admission/grant.py<br/>A place in one replica.<br/><i>to write: settle, stream_ended</i>"]
        RouteTableSource["<b>RouteTableSource</b><br/>core/contracts/routing/source.py<br/>The one way a gateway reads routes: a row on the hot path, the whole table to publish.<br/><i>to write: current, routes, watch</i>"]
        NodeAgent["<b>NodeAgent</b><br/>core/contracts/agent/node.py<br/>What a machine has and what runs on it, and the hands that start and stop it there.<br/><i>to write: agent_id, drain, engine_load, inventory, load, replicas, slices, undrain, unload</i>"]
        ReplicaRun["<b>ReplicaRun</b><br/>core/contracts/agent/supervising.py<br/>One run of a replica: a process tree on this machine (EngineProcess) or on an agent process (RemoteRun).<br/><i>to write: exited, gone, kill, poll, ready, spawned, terminate</i>"]
    end
    subgraph line["over a line"]
        LineModels(["<b>LineModels</b><br/>gateway/link/directory.py"])
        LeasedQuotaSource(["<b>LeasedQuotaSource</b><br/>gateway/link/copies.py"])
        LineAdmission(["<b>LineAdmission</b><br/>gateway/link/admission.py"])
        LineGrant(["<b>LineGrant</b><br/>gateway/link/admission.py"])
        WatchedRouteTable(["<b>WatchedRouteTable</b><br/>gateway/link/copies.py"])
        RemoteAgent(["<b>RemoteAgent</b><br/>coordinator/agents/remote.py"])
        RemoteRun(["<b>RemoteRun</b><br/>coordinator/agents/sessions/run.py"])
    end
    ModelsHere --- Models --- LineModels
    QuotaLedger --- QuotaSource --- LeasedQuotaSource
    PoolAdmission --- Admission --- LineAdmission
    PoolGrant --- Grant --- LineGrant
    RoutePublisher --- RouteTableSource --- WatchedRouteTable
    LocalAgent --- NodeAgent --- RemoteAgent
    EngineProcess --- ReplicaRun --- RemoteRun
```

Two words. A **replica** is a running copy of a model. A **worker** is our code inside an engine's own
environment (`engines/<kind>/worker/`, `engines/<kind>/backends/<engine>/worker/`); "gateway worker",
one process of a gateway of several, keeps its name because the public contract uses it.

**Imports go down only:** `bootstrap`, then `gateway` / `coordinator` / `agent`, then `router` and
`library`, then `engines`, `core`, `client`. The whole tree, the rules and how to add a model, an engine,
a kind or a step are in [CONTRIBUTING.md, "Code layout"](../CONTRIBUTING.md#code-layout).

---

**Contents**

- [The flow](#the-flow)

1. [Goals and non-goals](#1-goals-and-non-goals)
2. [Vocabulary](#2-vocabulary)
3. [Today](#3-today)
4. [The target in one picture](#4-the-target-in-one-picture)
5. [The cluster as processes: coordinator and node agents](#5-the-cluster-as-processes-coordinator-and-node-agents)
6. [The layers](#6-the-layers)
   - 6.1 [Control plane and data plane](#61-control-plane-and-data-plane)
   - 6.2 [Gateway and router](#62-gateway-and-router)
   - 6.3 [Coordinator: scheduling and placement across nodes](#63-coordinator-scheduling-and-placement-across-nodes)
   - 6.4 [Node agent](#64-node-agent)
   - 6.5 [Replica runtime](#65-replica-runtime)
   - 6.6 [KV cache management](#66-kv-cache-management)
   - 6.7 [Model registry and artifact store](#67-model-registry-and-artifact-store)
   - 6.8 [Multimodal pipelines](#68-multimodal-pipelines)
   - 6.9 [Observability and benchmarks](#69-observability-and-benchmarks)
   - 6.10 [Security and multi-tenancy](#610-security-and-multi-tenancy)
   - 6.11 [Deployment shapes](#611-deployment-shapes)
   - 6.12 [The kernel layer](#612-the-kernel-layer)
   - 6.13 [Concurrency and language policy](#613-concurrency-and-language-policy)
7. [Roadmap: from 0.8 to a cluster](#7-roadmap-from-08-to-a-cluster)
8. [How other open-source servers do it](#8-how-other-open-source-servers-do-it)
9. [Key design decisions and trade-offs](#9-key-design-decisions-and-trade-offs)
10. [Open questions](#10-open-questions)
11. [Sources](#11-sources)

---

## 1. Goals and non-goals

### Goals

- **One address for many models.** A client speaks the OpenAI-compatible `/v1` API to one
  gateway and names a model; the system finds (or starts) a replica of that model and answers.
  This is true today on one machine and stays true on a cluster.
- **A hub routing to replicas, one model per replica.** A replica is one running engine process
  serving one model in one mode. The hub (gateway plus coordinator) decides which replica takes
  a request, and where a new replica starts.
- **Zero-config on a single desktop.** `omnia-infer serve` on a laptop, or the install Omnia (the
  Anki add-on) runs for the learner, must keep working with no cluster vocabulary, no extra
  ports, no extra processes the user has to know about, on macOS, Windows and Linux.
- **The same code path from one box to many.** Scaling out is "run more node agents and let them
  join", not "switch to another product". A multi-node cluster can be simulated on one machine
  (and in CI) with processes, including failures.
- **Use the hardware well.** Lazy loading, idle unloading and packing many models onto few GPUs
  (today's strengths) stay; on top of them come continuous batching through the engines,
  cache-aware routing, tiered KV cache, prefill/decode disaggregation where it pays, and a place
  for custom CUDA/CPU kernels.
- **Text, speech, images and embeddings as first-class kinds**, not an LLM server with extras.
- **Measurable.** Every routing or kernel change can be judged by numbers (TTFT, TPOT, throughput,
  goodput under an SLO) from a benchmark the repository ships.

### Non-goals

- **Writing an inference engine.** vLLM, SGLang, llama.cpp, MLX, faster-whisper, diffusers and
  the TTS engines do the model math. omnia-infer orchestrates them; custom kernels plug *into*
  engines (section 6.12), they do not replace them.
- **Training or fine-tuning.**
- **A general-purpose container orchestrator.** On Kubernetes, omnia-infer uses Kubernetes for
  pods and nodes; outside it, the node agent supervises engine processes and nothing else.
- **Hyperscale features before they pay.** Multi-region, cross-cluster federation, a billing
  system and a model marketplace are out of scope. Disaggregation and remote KV tiers are in the
  design, but behind milestones that ship only when a benchmark shows the gain.
- **Breaking Omnia's contract.** The paths Omnia calls (`/health`, `/v1/*`, `/admin/*`) and the
  vendored `omnia_infer.client` stay stable or change with a documented migration.

---

## 2. Vocabulary

| Term | Meaning |
|---|---|
| **Model** | A catalog entry or a hand-written `[[models]]` entry: weights plus the engine that runs them. Identified by a bare id (`qwen3-4b-instruct`). |
| **Mode** | `cpu` or `gpu`. One model may be installed, and run, in both. Today a request picks one with the `X-Omnia-Mode` header. |
| **Model ref** | A model in a mode (`ModelRef`): the unit a pool serves. |
| **Engine** | One way of running models of one kind (llama.cpp, vLLM, faster-whisper, ...). Stateless description of what to launch. |
| **Replica** | One engine process serving one model ref, on one device (a "seat"). |
| **Pool** | The replicas of one model ref. |
| **Slice** | A set of devices a node agent owns: one GPU, several GPUs, or the CPU. |
| **Node agent** | A process that owns one slice on one machine, starts and supervises replicas on it, and reports what it sees. Plays the role of one node's master. |
| **Coordinator** | The control-plane process that knows every agent, decides placement, and tells agents what to run. |
| **Gateway / router** | The data-plane front door: API, auth, admission, and the choice of replica for each request. |
| **Seat** | Where a replica runs: an agent, a device on it, and the share of weights offloaded to system RAM. |

---

## 3. Today

### 3.1 What runs

One **gateway process** (FastAPI on uvicorn) is the whole server. It speaks the
OpenAI-compatible `/v1` API (chat, completions, embeddings, transcriptions, speech, voices,
images, models), the `/admin` API (models, engines, jobs, machine, settings, status, warm,
stop) and `GET /metrics` (Prometheus text, any valid token), plus `/health` without a token.
Behind it, every model runs as a **subprocess** started
from the engine's own virtualenv, bound to a loopback port. The gateway forwards each request
over HTTP to that port and relays the reply, chunk by chunk for a stream.

```mermaid
flowchart TB
    client["Client<br/>(Omnia, any OpenAI SDK)"]
    subgraph gw["one process (FastAPI)"]
        api["gateway.api<br/>telemetry: request id · metrics · access line<br/>routes + policy<br/>(tokens, scopes, lockout, body cap)"]
        svc["gateway.pipeline<br/>resolve · quota · account · dispatch"]
        mm["coordinator<br/>ModelManager · ReplicaPool"]
        rt["router<br/>filter → score → pick"]
        pl["coordinator.placement<br/>Placement (one per device probe)"]
        reaper["IdleReaper"]
        ag["agent<br/>LocalAgent"]
        inst["library.install<br/>engines · weights (sha256)"]
        dev["core.devices<br/>probes: nvidia · rocm · apple · vulkan · cpu"]
    end
    subgraph workers["engines: subprocesses on loopback ports"]
        w1["llama-server<br/>qwen3 · gpu"]
        w2["vllm serve<br/>model · gpu"]
        w3["faster-whisper · mlx-whisper<br/>worker · cpu / gpu"]
        w4["piper / kokoro<br/>worker · cpu"]
        w5["diffusers<br/>worker · gpu"]
    end
    client -->|"HTTP /v1, /admin<br/>Bearer token<br/>X-Omnia-Mode"| api
    api --> svc
    svc -->|"a place, please"| mm
    mm -.-|"which copy"| rt
    mm -->|"a seat for a new replica"| pl
    pl -.-|"device facts"| dev
    mm -->|"load it there"| ag
    ag -->|"starts, watches, stops"| workers
    svc ==>|"httpx to 127.0.0.1:port"| workers
    reaper -.->|"stop_if_idle"| mm
    api -.->|"/admin: prepare / fetch / remove jobs"| inst
```

### 3.2 The request path

1. The outermost middleware (`TelemetryMiddleware`) gives the request its id: the client's
   `X-Request-Id` when it is 1 to 128 of `[A-Za-z0-9._:-]`, else a new one. The id is echoed on
   every response (the guard's refusals and a 500 from an exception no handler takes included),
   forwarded to the engine in place of the client's, and ends every log line written while the
   request is served. Once the request is over it is counted under its route template in the
   metrics `/metrics` renders, and logged once: the access line, as text or JSON lines
   (`[logging] format`).
2. `gateway.api.policy` checks the bearer token against hashed tokens in `state/tokens.json`
   (`TokenStore`), applies the scope table (`ScopePolicy`: `/v1/*` needs `use`, model downloads
   and removals need `admin`, an unmatched route needs `admin`), the wrong-token lockout and the
   body-size cap.
3. The `Pipeline` takes it through its steps (`gateway/pipeline/stages/`), in one order. `Resolve`
   finds the model ref: the body's bare `model` id and the `X-Omnia-Mode` header (`cpu`/`gpu`;
   absent: the mode it is loaded in now, else GPU where it is installed and runnable, else CPU).
   The header never reaches an engine. `Quota` asks the tenant's allowance, only with `[tenants]`.
   `Account` hands on what the reply used. `Dispatch` asks for a place, sends, and gives it back.
4. The place comes from the `Admission`: `ModelManager` finds the ref's `ReplicaPool` (built on
   first use by `ReplicaPoolFactory` from the catalog or the hand config), and the pool gives the
   request a `Grant`: one replica, and one slot in it.
5. `ReplicaPool.pick()` sends the request to the running replica with the least load as the
   gateway counts it (requests in flight, waiting for a slot, and streams still being relayed),
   or starts one: the first request to find the pool stopped asks `Placement` for a seat and
   begins the start; every later request waits for that same start, at most `[queue]
   load_wait_seconds`, else `503 model_not_ready` with `Retry-After` while the load goes on.
6. The replica admits as many requests at once as its engine batches
   (`Engine.sequence_limit()`: one for an engine that does not batch, llama.cpp's `-np` slots,
   vLLM's `--max-num-seqs`, which it is always started with, 256 unless set); a streamed reply
   holds its slot until its headers, then counts in the replica's load until its last chunk.
   Past the limit a request waits in the replica's FIFO room (`RequestQueue`, 16 deep); a full
   room answers `503 queue_full`.
7. `ReplicaSender` sends it where the grant says (`http://127.0.0.1:<port>`, or a node's proxy)
   with httpx, rewriting `model` to the engine's own name. The grant is settled with what became
   of it; a request that never reached an engine may be asked for and sent again. A streamed reply
   is relayed by `StreamRelay`; the replica counts as busy until the last chunk.

Steps 3 to 7 in one picture. The rounded boxes are the steps; the same in one process and in a gateway
worker, which differ only in who answers their two questions:

```mermaid
flowchart LR
    route["a route<br/>gateway/api"] --> r(["Resolve<br/>which model"])
    r --> q(["Quota<br/>may its tenant ask"])
    q --> a(["Account<br/>what the reply used"])
    a --> d(["Dispatch<br/>a place, and the send"])
    d ==>|"ReplicaSender"| e["the engine"]
    r -.->|"model? mode?"| models{{"Models"}}
    d -.->|"Ask → Grant"| adm{{"Admission"}}
    models --- here["ModelsHere<br/>the coordinator, in this process"]
    models --- there["LineModels<br/>the table's copy, else over the line"]
    adm --- pools["PoolAdmission<br/>the pools, in this process"]
    adm --- line["LineAdmission<br/>over the line, to PoolAdmission"]
```

### 3.3 Placement, packing and draining

`Placement` (one per device probe) seats a replica that needs *M* MiB, in this order:

- **a.** onto a GPU this server already holds with room for *M*, the one it leaves fullest (best
  fit);
- **b.** onto a new, free GPU while fewer than `max_gpus` are held;
- **c.** onto a held GPU after unloading the least recently used **idle** models there;
- **d.** with part of the weights in system RAM, for an engine that can (llama.cpp GPU layers,
  vLLM `--cpu-offload-gb`), at most `max_offload` of them and only while RAM has room;
- **e.** otherwise it waits: the least recently used models whose going makes room are
  **drained** (in-flight requests finish, new ones wait at the pool's door), then unloaded, and
  the load goes ahead. Waiting loads are served first come, first served.

What a replica holds of its device is what its launch says when the engine knows better than
the model's declared need: vLLM preallocates `gpu_memory_utilization` of the whole card, so it
counts as that share (`utilization × total`, the share possibly reduced to what was free at its
start); any other replica counts as its need, less the share it offloads.

**More replicas** (`[replicas."<id>"] max`, 1 unless set): once every running replica of a pool
has stayed full (its load at the sequence limit) for 10 s, one more starts in the background on
a fresh, free GPU, while fewer than `max_gpus` are held (`Placement.place_spare`). It never
unloads, drains or offloads anything; the request that noticed is never held for it; a spare
with no seat is only logged, and one still waiting for its seat is given up when its pool starts
draining. With `max_gpus = 1` a second replica never starts.

Nothing in flight is ever interrupted. A model never spans GPUs. With `[devices] exclusive` (on
by default) a model never starts on a GPU where another OS user computes (process owners are
read from `nvidia-smi`/`rocm-smi` pids). The `IdleReaper` unloads a replica idle past the
timeout (30 minutes by default).

On a Mac the Apple probe reports one unified device, and every GPU-mode model counts its
declared need against it: llama.cpp's text model and, since 0.20, the speech model on the Mac's
GPU (mlx-whisper, D35) alike. Two such models compute on one GPU and both slow down while they
overlap; nothing arbitrates between them, as between any two models on one GPU.

### 3.4 Where things live

| What | Where | Module |
|---|---|---|
| Catalog of pinned models (URL, size, sha256 per file) | package data | `library/catalog` |
| Engine envs (one venv per engine and platform build, from lock files) | `<home>/engines/` | `library/install/engine.py`, `library/install/env/` |
| Weights | `<home>/models/` or `--models-dir` | `library/install/fetch` |
| Install record, model library | `<home>/state/*.json` | `library/install/state` |
| Tokens (sha256 only; scopes and tenant, 0.16) | `<home>/state/tokens.json` | `core/home/tokens.py` |
| Tenants' terms (`[tenants]`, `[tenants."<name>"]`; 0.16) | `<home>/config.toml` | `core/home/tables/tenants.py` |
| Tenants' usage per UTC day (only with `[tenants]`; 0.16) | `<home>/state/usage.json` | `coordinator/quota/books.py` |
| Settings (`[devices]`, `[queue]`, `[logging]`, `[engines.*]`, `[context."<id>"]`, `[replicas."<id>"]`, `[[models]]`) | `<home>/config.toml` | `core/home` |
| Running replicas, placement, queues | gateway memory (with `[gateway] workers` > 1: the supervisor's, one copy; 0.18) | `coordinator/` |
| Gateway workers' shape and lifecycle (`[gateway] workers`, `serve --workers`; 0.18) | supervisor memory; `<home>/config.toml` | `bootstrap/shapes/`, `gateway/workers/` |
| Central admission for gateway workers (tickets each worker holds; 0.18) | supervisor memory | `coordinator/gateways/` |
| A gateway worker's copies: route table (watched), quota leases, its supervisor stream (0.18) | worker memory, rebuilt from the supervisor | `gateway/link/` |
| The tokenizer lanes: each model's tokenizer and template, the PrefixStore of encoded prompt segments (only for pools whose engines stream KV events, with the `[kv]` extra; 0.19) | lane processes' memory, beside the routing process | `router/prompts/` |
| Metrics (rendered at `/metrics`) | gateway memory (0.18: the supervisor merges its workers') | `core/telemetry`, `coordinator/metrics.py`, `gateway/metrics.py` |
| Engine logs | `<home>/state/logs/` (one per model) | `core/process/output.py` |
| The gateway's own log and access lines | stderr, text or JSON lines | `core/telemetry/log_format.py`, `gateway/api/telemetry.py` |

### 3.5 What is already right, and what limits it

**Right, and kept:** a strict layer chain checked by `tests/architecture/`; engines as registered
strategies (`@register_engine`) rather than switches, each declaring how it batches; every asset
pinned by size and sha256; engines isolated in their own venvs with a stdlib-only worker API;
a `WorkerLauncher` protocol already named as the seam for a remote launcher; lazy load, idle
unload, LRU room-making and FIFO draining; the stdlib-only client contract Omnia vendors; one
request id from the client to the engine, a `/metrics` whose labels are bounded by construction,
and `omnia-infer bench` to measure any change from outside.

**Limits a larger system must lift:**

- **One process is control plane and data plane.** Placement state, queues, the reaper, the
  metrics and the HTTP relay all live in the gateway's memory; it cannot see or use another
  machine.
- **Admission counts requests, not work.** A replica admits up to its engine's sequence limit and
  queues 16 more; it does not weigh prompt length, KV-cache use or the engine's own queue. Since
  0.12 a saturation detector can shed load before the room is full, but it counts requests the
  gateway holds, not the engine's own queue or KV use (those come with 0.13's heartbeats).
- **Replicas are few and simple.** `[replicas."<id>"] max` adds replicas only on a free GPU,
  never by making room, and only after 10 s of saturation; nothing scales a pool down when its
  load falls but the idle reaper, and the pick is "least loaded" with no other signal.
- **Routing knows the KV cache only approximately.** Since 0.12, with several replicas of one
  model, a request goes where the gateway last sent its prompt's start (character-chunk hashes)
  or its session; the gateway cannot see what an engine evicted, so its prefix hits are a
  prediction (KV events and the precise index are 0.17).
- **The engines' own telemetry is not collected.** `/metrics` is the gateway's view; vLLM's
  metrics and per-request spans are not scraped or merged (deferred to the node agent, 0.11),
  and there are no traces.
- **No sleep before unload, no SGLang.** An idle vLLM is unloaded whole, and SGLang is not an
  engine yet (both deferred from 0.10).
- **Rate limits and quotas do not exist** beyond the wrong-token lockout; scopes are `use` and
  `admin` only (`/admin/status` shows a replica's launch command to `admin` only).

---

## 4. The target in one picture

```mermaid
flowchart TB
    subgraph clients["Clients"]
        c1["Omnia (desktop)"]
        c2["OpenAI SDKs, tools"]
    end
    subgraph cp["CONTROL PLANE"]
        coord["Coordinator<br/>cluster view · placement · autoscaling<br/>model registry · tokens · quotas"]
        store[("durable state<br/>home/state (desktop)<br/>SQLite or k8s objects (cluster)")]
    end
    subgraph dp["DATA PLANE"]
        gw["Gateway / router<br/>OpenAI API · auth · admission · flow control<br/>filter → score → pick · stream relay"]
        idx["KV block index<br/>(router-side, from engine events)"]
    end
    subgraph n1["node A"]
        a1["node agent<br/>slice: gpu0"]
        r11["replica<br/>vLLM · model X"]
        r12["replica<br/>llama.cpp · model Y"]
    end
    subgraph n2["node B"]
        a2["node agent<br/>slice: gpu0-1"]
        r21["replica<br/>vLLM · model X"]
        r22["replica<br/>whisper · STT"]
    end
    subgraph n3["node C"]
        a3["node agent<br/>slice: cpu"]
        r31["replica<br/>piper · TTS"]
    end
    kv[("KV tiers<br/>GPU → CPU → disk → remote")]
    art[("artifact store<br/>pinned, sha256")]

    clients --> gw
    gw <-->|"route table,<br/>replica load"| coord
    coord --- store
    coord <-->|"agent protocol<br/>register · heartbeat · place · drain · unload"| a1 & a2 & a3
    gw ==>|"inference traffic"| a1 & a2 & a3
    a1 --> r11 & r12
    a2 --> r21 & r22
    a3 --> r31
    r11 & r21 -.->|"KV events"| idx
    r11 & r21 -.-|"offload / share"| kv
    a1 & a2 & a3 -.-|"fetch weights"| art
```

Three rules hold the picture together:

1. **The coordinator decides, the agent does, the gateway routes.** Only the coordinator changes
   what runs where; only an agent starts or stops a process; only the gateway touches a
   request.
2. **One protocol, any distance.** The coordinator speaks to an in-process agent through the same
   interface it uses for an agent on another host; only the transport differs.
3. **Agents are the source of truth for what is running.** The coordinator's view is rebuilt from
   agent reports after any restart; it never assumes a process exists because it once asked for
   it.

---

## 5. The cluster as processes: coordinator and node agents

This is the central idea of the design. **A cluster is simulated with processes: one process
plays the role of one node's master (the node agent), and the control plane talks to N of them
over the same protocol it would use across real machines.**

### 5.1 Today's gateway, split in two roles

Today's gateway process already contains both roles; the design names them and puts an
interface between them.

| Today | Coordinator role | Node-agent role |
|---|---|---|
| `ModelManager` (registered refs, `admit`) | the cluster route table and pool registry | the replicas it supervises locally |
| `Placement` (per probe; `max_gpus`, offload, LRU, FIFO waits, draining) | cluster-wide placement over every agent's slices | a local admission check ("is the memory really free?") |
| `DeviceProbe`s, `ProcessOwners` | consumes the inventory | runs the probes, reads owners, reports eligibility |
| `ReplicaPool` (pick by load, door, queues, scale-out) | the gateway keeps the per-pool queue and door | — |
| `EngineProcess`, `WorkerLauncher`, `ProcessTree` | — | starts, health-checks and stops engine processes |
| `IdleReaper` | idle policy (decides) | reports `last_used`, executes the unload |
| `library/install` (envs, weights) | the registry: what should exist | the installer: makes it exist on this node's disk |
| `gateway/api`, the `Pipeline`, tokens | gateway (data plane) | — |

On a desktop the two roles stay in **one process**: the coordinator calls a `LocalAgent` object
directly. The split is an interface, not a deployment requirement.

### 5.2 The agent contract

The contract is defined once, as data classes and an abstract `NodeAgent` interface, in
`core/contracts/agent/` (`messages.py`, `node.py`, `protocol.py`): beside what the other boxes say to
each other, and below all of them. The messages are frozen dataclasses of plain values that the
client's `Codec` round-trips, so they cross HTTP unchanged. Implementations: `LocalAgent`
(in-process calls), `RemoteAgent` (the same calls over HTTP), and a `FakeAgent` for tests.

**Agent → coordinator**

| Message | When | Carries |
|---|---|---|
| `register` | on start, and after any lost lease | agent id (stable, from its home), version, protocol version, address it can be reached at for data (if any), labels (zone, role), and the full **inventory**: slices and devices (kind, total/free MiB, utilisation, eligibility under `exclusive`), host RAM, engines prepared per mode, weights present on its disk, replicas already running (for adoption) |
| `heartbeat` | every 1-2 s | lease renewal plus deltas: device free memory and utilisation, per replica `state`, in-flight, waiting, streams, `last_used`, engine load gauges (queue depth, KV usage) when the engine exports them |
| `event` | as they happen | replica `starting → ready → draining → stopped/failed` (with the run-log tail on failure and a reason code such as `insufficient_memory`), job progress for fetches, eligibility changes (another user arrived on a GPU) |

**Coordinator → agent (commands)**

| Command | Meaning | Agent's guarantees |
|---|---|---|
| `place(replica_id, model_ref, seat, launch_spec, generation)` | start a replica on a device with a given offload share | idempotent on `(replica_id, generation)`; verifies free memory locally before launching and refuses with `insufficient_memory` or `in_use_by_another_user` rather than overcommitting |
| `drain(replica_id, deadline)` / `undrain` | stop accepting new requests, let in-flight finish | never interrupts an in-flight request before `deadline` |
| `unload(replica_id, reason)` | stop the process | process tree killed (POSIX group / Windows job), memory reported free only once the OS says so |
| `fetch(model, mode)` / `prepare(engine, mode)` / `remove(...)` | make weights or an engine env exist (or not) on this node | runs as a local job with progress events; verifies sha256 |
| `report` | send a full inventory now | — |

**The agent speaks for its engines.** Engines differ in what they export (vLLM and SGLang name
their Prometheus gauges differently; llama.cpp and the stdlib workers export little). The agent
scrapes each engine on loopback, **normalises** the gauges into one small vocabulary (running,
waiting, KV usage, cached tokens), and publishes **only what changed**, plus a slower heartbeat
that proves it is alive. The same holds for KV events (section 6.6): the agent relays them in
one normalised shape. The coordinator and gateway never learn an engine's own formats, and never
poll N engines themselves.
*Since 0.13.1:* an agent scrapes through one HTTP client kept for its life, and an engine run
that answers its gauges path is not there (`404`, or `501`: llama.cpp started with
`--no-slots`) is logged once and not asked again for that run; its load stays unknown, never
zero.

**Resync by snapshot.** Whenever a subscriber (the coordinator, or a gateway's KV index)
connects or reconnects, it asks the agent for a full snapshot of its state, delivered **inside**
the same ordered stream as the deltas. The snapshot's position in the stream is the boundary:
everything after it applies on top of it, so no sequence numbers or clocks are needed to rebuild
state after a restart. Subscribers keep that state in memory, written only by this event stream
(one writer per store) and read without locks; the code is the same on a desktop and a cluster.

From 0.13 the wire form of these messages is a protobuf schema checked into `contracts/`
(`omnia.agent.v1`), with conformance vectors; the dataclasses are verified against it rather than
generated from it (D10, D16).

**Transport.** Commands and reports travel on an **agent-initiated control channel**: the agent
dials the coordinator (proto3 JSON over HTTP/1.1 on Connect-style unary paths, with a long-poll
for commands; binary protobuf or gRPC on the same schema only if message rates ever demand it,
D10). Agent-initiated dialling works through NAT and tunnels, which matches how omnia-infer is
deployed today (a home server published through a tunnel), and means a coordinator never needs to
reach into a node to give orders.

**Leases and generations.** Each registration gets an epoch; each `place` carries a generation.
If an agent's lease expires, the coordinator marks its replicas `lost` and stops routing to
them. When the agent comes back it re-registers with the replicas it still runs; the coordinator
adopts those that match its desired state and tells the agent to unload the rest. An agent that
loses the coordinator keeps its running replicas through a grace period (so a coordinator restart
does not drop a learner's session), then unloads idle ones.

**As built in 0.13 (protocol v1).** `contracts/omnia/agent/v1/agent.proto` is the schema and
`PROCESS.md` beside it the agent process's contract; the calls are `Register`, `Report` and
`PollCommands` on `/omnia.agent.v1.AgentControl/`, with the run's secret as a bearer token, on a
loopback port of the coordinator's own. Simplifications, each to be lifted additively:

- every report carries the agent's whole state (its slices with eligibility, its replicas with
  generation and pid, its engines' last loads): no deltas yet. One sender posts the queued
  events in order, then a snapshot taken after them, every heartbeat and at once when an event
  is queued; a run is ended only when a snapshot after its `SPAWNED` no longer shows it;
- the commands are `place` and `unload` (a oneof); `drain`/`undrain` stay on the coordinator
  (with the direct data path, below, the gateway's door is the only way in), `report` is
  unneeded, and `fetch`/`prepare` come with 0.14.1 (0.14 reports holdings, section 6.7);
- no adoption: an agent that registers again is told to unload every replica it reports, and
  its models start again wherever placement puts them;
- the timing is the coordinator's: a 5 s lease, a 1 s heartbeat, a 2 s long-poll. A lease runs
  out after 5 s without a report (time the coordinator itself did not run counts against
  none, 1.7.2: it could read no report then); the fleet loses an agent at once when its process
  exits (and kills, by the group ids it last reported, the engines it left on POSIX); an agent
  lost but alive for three leases is killed and started again; an agent with no answer from the
  coordinator for three leases unloads everything and exits;
- the agent looks before it starts anything (the device is its own, eligible, and has the
  launch's `device_mib` free) and refuses rather than overcommit (D4).

The Python dataclasses keep their attribute names; `ProtoJson`'s schema maps the few that differ
on the wire (`offload` is `offload_fraction`, `kv_usage` is `kv_usage_fraction`, an
eligibility's `reason` is its `detail`), and `tests/contracts/` checks every message against the
descriptor set.

**As built in 0.14 (remote agents, D18).** Other machines' agents speak the same v1, every
change an additive proto3 field or enum value (`buf breaking` stays green):

- **Identity.** A node agent dials the coordinator's `[nodes]` listener, a second listener of
  its own with TLS, and presents a node token (`token issue --node`), kept in a store of its
  own (`state/node_tokens.json`). The token's name is the node: it registers under that name
  only (403 otherwise), and a report or poll made with another node's token is told to
  register again. Its registration carries `data_url` (its proxy) and `platform`
  (`linux/cuda`); a node of another minor version or platform is refused (403), as its launches
  are built from the coordinator's own environment.
- **Holdings.** Each snapshot carries `installed`: the engines prepared on the node (an
  operator's own binary aside) with their modes, and the models whose weights are in its
  weights folder. Every device a node reports is stamped with its node (`gpu-b/nvidia:0`), and
  stripped again in what it is sent; this host's agents keep 0.13's ids and bytes.
- **Lease and epochs.** A node's lease is `[nodes] lease_seconds` (5 by default), its heartbeat a
  fifth of it; this host's agents keep 0.13's timing. Each registration gets a data token for
  its proxy (`Lease.data_token`, new at every epoch). Epochs start at a random 30-bit base for
  each run of the coordinator, so the epochs of a node that outlived a restart are never reused.
- **No exit on orphan.** A node agent cut off for three leases unloads everything and keeps
  registering, with a backoff: nothing on its machine would start it again. A refusal (a
  revoked token, another version) is still exit 2; with `--token-file` the token is read again
  first, so a rotated token needs no restart.
- **Still no adoption.** A node that registers again (after a partition, or a coordinator
  restart) is told to unload what it reports; its models start again wherever placement puts
  them. A node ends what its last run left behind at its next start (Linux: an orphan ledger,
  and only engines carrying its mark).

**As built in 1.0 (drain, D37).** The `drain(deadline)` above is the agent's, not a command: an
agent told to stop (`SIGTERM`; `CTRL_BREAK` on Windows) with `--drain-seconds` above 0 (120 by
default; `serve`'s own agents are started with 0) keeps reporting and polling, says
`Snapshot.draining = true` (field 5, in a registration made meanwhile too) and refuses any
`place` (`FAILED`, `START_FAILED`). The coordinator then places nothing on its devices
(`RemoteAgent.accepts`), and the model manager's retire watch (every 0.5 s) retires each replica
there: listed `ROUTE_STATE_DRAINING` (routing.v1, 3) and never chosen, one more started on
another GPU when one is free (`place_spare`: nothing is unloaded for it, whatever
`max_replicas`), and each unloaded once its load is 0. The agent exits 0 once it runs nothing,
once its deadline passes (it unloads what is left; nothing in flight is cut before), or once the
coordinator has not answered for a lease; a second signal stops it at once. Upgrading the nodes
is restarting each node's service in turn: no admin call. The coordinator takes a node of its
own `major.minor` only, so rolling upgrades hold within a minor (Q16).

### 5.3 Data path: proxy through the agent, or route directly

Two ways for a request to reach a replica once the router has picked it:

| | **Agent proxy** (default) | **Direct to replica** (optional) |
|---|---|---|
| Path | gateway → agent's data port → engine on loopback | gateway → engine's own port |
| Engines exposed to the network | none; they keep binding 127.0.0.1 | yes, on a private network |
| Auth | one node credential between gateway and agent | engine port must be protected by the network |
| Cost | one extra local hop (sub-millisecond on loopback, a few hundred microseconds across a LAN) | fewest hops |
| Fits | desktop, home servers, any untrusted network | Kubernetes pod network, or a GIE-style proxy that picks the endpoint |

**Phase 2 routes directly (0.13).** With every agent on the gateway's own host, a request goes
straight to its replica's loopback port, as in phase 1; the agent proxy arrives with remote
agents in 0.14. Three reasons: a refused connection to the engine's port means no byte reached
it, so a request is resent with certainty that it had not started (through a proxy, a 502 is
ambiguous); a stalled control plane (a paused agent) never stalls the data path, so the
requests its engines hold finish; and the hot path stays byte-identical to the in-process one,
so the two modes compare like for like. On one host nothing is exposed either way: engines
still bind 127.0.0.1. The seam is the replica's target: `127.0.0.1:<port>` for this host's
agents, the agent's proxy for another machine's (0.14).

**Phase 3 proxies (0.14).** A replica on another machine is reached through its node agent's
data port (`ReplicaProxy`), never at its engine's port: over TLS checked against the operator's
CA (`[nodes] ca`), with the node's data token for the epoch and `X-Omnia-Replica: <replica
id>/<generation>`. The certainty of phase 2 is kept: the proxy answers `503` with
`X-Omnia-Unsent: 1` when nothing reached an engine (a run it does not hold, or an engine that
refused the connection), and that, like a connection to the proxy that could not be made, is
sent again within `load_wait_seconds`; anything after the proxy began to forward is never sent
again. Streams pass through chunk by chunk, and a caller that leaves closes the engine's
response at once. An engine says whether it keeps its connections (`Engine.keeps_connections`):
`llama-server` ends one after a streamed reply although it promised to keep it, and a request
already on its way there would be lost, answered or not nobody could say. So each request to it has
a connection of its own (`Connection: close`; to a node's proxy the header
`X-Omnia-Engine-Connection: close`, for the proxy's own connection to the engine). A node whose proxy cannot be connected to three times in a row is lost
(`unreachable`) as a lease that runs out is, and the requests it held on quiet connections fail
then. This host's agents keep the direct path: a `per-gpu` request is byte-identical to 0.13's.

Client → replica routing that bypasses the gateway altogether is **not** offered: the gateway is
where tokens, quotas, accounting and the KV-aware choice happen. On Kubernetes the "direct" path
is what the Gateway API Inference Extension does: an Envoy-based proxy asks an endpoint picker
which pod to send to and then sends the bytes itself (section 6.11).

### 5.4 Where state lives

| State | Owner | Durability | Rebuilt from |
|---|---|---|---|
| Tokens, scopes, quotas | coordinator | durable (`state/tokens.json` today; a table later) | — |
| Model registry: what is offered, pinned assets | coordinator (catalog is package data) | durable | package + `config.toml` |
| Desired state: which replicas should exist, where | coordinator | soft; optionally journaled | agents' reports + policy |
| Observed state: devices, replicas, load | agents (truth), coordinator (cache) | soft | heartbeats |
| Weights and engine envs on a node | agent | durable on that node's disk | the agent scans its disk (stat by pinned size, as 0.7.6 does) |
| Route table: each model's replicas, profile and limits (0.15) | coordinator | soft | rebuilt from the pools and the agents' reports at every read |
| Request queues, doors, in-flight counts | gateway; with gateway workers (0.18), the supervisor (one copy) | soft | lost on gateway restart (clients retry); a lost worker's tickets are released by the supervisor |
| A gateway worker's route table and quota leases (0.18) | gateway worker (a copy) | soft | the supervisor's `Watch` and quota `Lease` on (re)connect |
| KV block index | router | soft | engines' KV events (and a full re-sync on reconnect) |
| KV cache contents | engines and KV tiers | soft (a cache) | recomputed on a miss |

The coordinator's durable state on a desktop is today's home folder. On a cluster it is a small
embedded store (SQLite with a single writer), or Kubernetes objects when running there.

### 5.5 Three phases of the split

**Phase 1: the agent role in-process, behind an interface.** No new process, no new port; the
desktop behaves exactly as 0.8.

```mermaid
flowchart LR
    client["client"] --> gw
    subgraph proc["one process: omnia-infer serve"]
        gw["gateway / router"]
        co["coordinator<br/>(cluster placement over 1 agent)"]
        la["LocalAgent<br/>slice: whole machine"]
        gw <--> co
        co -->|"NodeAgent interface<br/>(direct calls)"| la
    end
    la --> e1["engine proc<br/>model X"] & e2["engine proc<br/>model Y"]
    gw ==>|"loopback HTTP"| e1 & e2
```

**Phase 2: agents as separate processes on localhost.** The same interface, now over HTTP on
loopback. One agent per GPU turns one box into an N-node cluster ("virtual nodes"); killing an
agent process is a node failure. This is the dev, test and CI story.

```mermaid
flowchart LR
    client["client"] --> gw
    subgraph main["process: gateway + coordinator"]
        gw["gateway / router"]
        co["coordinator"]
        gw <--> co
    end
    subgraph ag0["process: agent 0"]
        a0["slice: gpu0"]
    end
    subgraph ag1["process: agent 1"]
        a1["slice: gpu1"]
    end
    subgraph agc["process: agent cpu"]
        ac["slice: cpu"]
    end
    co <-.->|"agent protocol over 127.0.0.1"| a0 & a1 & ac
    gw ==>|"data via agent proxy"| a0 & a1 & ac
    a0 --> e0["engine: model X"]
    a1 --> e1["engine: model X (2nd replica)"]
    ac --> e2["engine: whisper"]
```

As built in 0.13: `serve --agents per-gpu`, with the data path direct to each replica's port
rather than through the agent (section 5.3).

**Phase 3: remote agents.** Agents on other hosts join with a node token over TLS. Nothing in the
coordinator changes; placement simply sees more slices, with a `node` label for locality.

As built in 0.14: `omnia-infer agent --coordinator https://gw:8723 --agent-id gpu-b
--data-listen ...` on the other host, `[nodes]` on the gateway, with `serve --agents per-gpu`
(local agents and nodes) or `--agents none` (nodes only). A cluster is homogeneous in 0.14: every
node shares the gateway's OS and accelerator family and its minor version.

```mermaid
flowchart LR
    client["clients"] --> gw
    subgraph hostA["host A"]
        gw["gateway / router"]
        co["coordinator"]
        aA["agent (local)<br/>slice: gpu0"]
        gw <--> co
        co --> aA
    end
    subgraph hostB["host B"]
        aB["agent<br/>slice: gpu0-3"]
    end
    subgraph hostC["host C (laptop, CPU)"]
        aC["agent<br/>slice: cpu"]
    end
    aB -.->|"dials in: register, heartbeat<br/>(TLS + node token)"| co
    aC -.->|"dials in"| co
    gw ==>|"data over TLS"| aB & aC
    gw ==>|"loopback"| aA
```

### 5.6 Testing a cluster on one box

- A **fake engine** (a stdlib worker that streams deterministic tokens and simulates load time,
  memory and KV events) lets CI run 2-8 agents on a runner with no GPU and assert routing,
  placement and failure behaviour.
- **Failure injection:** kill an agent (lease expiry, replicas marked lost, requests retried
  elsewhere); kill an engine (agent reports `failed`, coordinator re-places); pause an agent
  (`SIGSTOP`: heartbeats stop but TCP stays up, the slow-node case).
- **Partitions:** a small fault proxy between coordinator and an agent drops or delays the
  control channel but not the data path, or the reverse, to test that a half-partitioned node
  is drained rather than double-booked.
- **Determinism:** the coordinator's clock and the agents' heartbeat cadence are injectable, as
  `Lockout` already takes a clock.

---

## 6. The layers

Each layer lists its responsibilities, its interfaces, and how today's modules evolve into it.

### 6.1 Control plane and data plane

| | Control plane | Data plane |
|---|---|---|
| Processes | coordinator (+ agents' control side) | gateway/router (+ agents' proxy side, engines) |
| Changes | what runs where, who may do what, what is installed | nothing durable; moves bytes |
| Latency budget | seconds (a model load takes tens of seconds anyway) | microseconds to milliseconds per request |
| Failure | degrades to "no new placements"; running replicas keep serving | a gateway restart drops in-flight requests; clients retry |
| Scale | one active coordinator (a standby later) | N gateway workers on the coordinator's host, one shared listening socket (0.18); N gateways behind a load balancer, each with the same route table (later) |

The control plane publishes a **route table** to the data plane: for each model ref, its ready
replicas, their addresses and static attributes (device kind, role, engine), plus a stream of
load updates. Gateways never place; when no replica of a model exists, the gateway asks the
coordinator to place one and holds the request in the model's waiting room, exactly as
`ReplicaPool.pick()` does today. From 0.15 the route table is a schema of its own
(`omnia.routing.v1`) that the gateway reads only through a `RouteTableSource`; it also carries
the routing profiles and admission limits, so `config.toml` is read by the coordinator alone and
a gateway in another language would never parse it (section 6.13).

*As built in 0.15* (D20). The coordinator's `RoutePublisher` is the in-process
`RouteTableSource`: it builds a model's row from its pool at each read (its replicas in the
pool's order, `READY` once started and `STARTING` while starting, each with its node, device,
address and the engine gauges its agent last reported; the profile, absent for a pool of one
replica; the limits; whether the pool drains), so in process the table is never stale. Every
pool chooses over the row its source gives (`ReplicaPool._routes`; its own row while
unregistered). Out of process, the whole table is a state-of-the-world snapshot, versioned
within a random epoch per coordinator run (a version only when its content changed), served by
`Watch` (`POST /omnia.routing.v1.RouteTable/Watch`, a long-poll answered at once for another
epoch or an older version, else on a change or after at most 30 s) on the run secret's control
listener (`serve --agents per-gpu`); a node's credential never reads it, and a desktop serves
none. A watcher looks again every 0.5 s besides the pools' change signal, so an external
reader is at most that tick, one agent heartbeat (1 s on this host, a fifth of the lease for a
node) and its round trip behind. Admission and the send stay in `ReplicaPool` until 0.18: only the
choice moved behind the table.

*Since 0.18* (D27, D29). With `[gateway] workers` above 1 the data plane is N gateway worker
processes on the coordinator's host; the coordinator's process becomes their **supervisor** and
keeps the one copy of the rooms, the router and the KV index. A worker reads the table through
`Watch` (a `WatchedRouteTable`) to resolve models and find a replica's address and tokenizer,
and asks the supervisor for every admission (section 6.2).

*Since 1.0* (D37). A replica on a draining agent's device is in the table as
`ROUTE_STATE_DRAINING`: still running, finishing what it holds, never chosen (a reader that does
not know the value reads it as unspecified, which is never chosen either).

**Evolution.** Today's `server.api` + `server.services.inference` become the gateway. Today's
`ModelManager` + `Placement` + `IdleReaper` become the coordinator. Today's `Worker` +
`WorkerLauncher` + `devices` become the agent. In phase 1 all three are one process.

### 6.2 Gateway and router

**Responsibilities**

- **API surface.** OpenAI-compatible `/v1` (chat, completions, embeddings, audio, images,
  models) and `/admin`; later, optionally, other wire formats (an Anthropic-style messages
  route) as thin parsers in front of the same pipeline. `/health` stays unauthenticated.
- **Authentication and scopes** (section 6.10).
- **Admission and flow control.** Bound what waits: a per-model waiting room (today's
  `RequestQueue`), then per-tenant fairness and priorities (a fair queue per flow, displacement
  of lower-priority queued work under saturation), and a **saturation detector** that sheds load
  early, `429` + `Retry-After`, only when **every** candidate replica is over its queue or KV
  threshold, instead of piling up work that will miss its deadline (`503` stays the answer when
  no replica is ready at all, as `model_not_ready` is today). This follows the flow-control
  design of the Gateway API Inference Extension. A detector can run in shadow mode first (it records
  what it would have refused), so its thresholds are tuned on real traffic before it refuses
  anything.
- **Routing**: choose a replica for each request.
- **Relay.** Stream SSE chunk by chunk, count a stream as in flight until its last chunk, cancel
  upstream when the client goes away.

**The routing pipeline.** A request goes through **filters → scorers → picker**, each a
registered plugin (the same registry pattern as engines and probes), configured per model by a
named **profile**:

| Stage | Plugins (first ones to build) |
|---|---|
| Filters | model and mode match (today's `Resolve`); device kind (`X-Omnia-Mode`); role (prefill, decode, encode); not draining; healthy |
| Scorers (weighted) | **load**: in-flight + waiting **as the gateway counts them** (cheap, always on, and exact at dispatch time, when engine gauges still lag behind a burst); **queue depth** and **KV utilisation** from engine metrics; **prefix affinity** (approximate: hash of the prompt's leading blocks seen recently per replica; precise: the KV block index of section 6.6); **session affinity** (a conversation keeps returning to the replica that holds its earlier turns); **token load** (prompt tokens queued but not yet prefilled, plus the uncached part of this prompt) |
| Picker | max score, ties broken at random; weighted random for gentle spreading |
| Profile handler | single profile (default); P/D (pick a decode replica, then decide whether a separate prefill pays, and pick a prefill replica); E/P/D for multimodal |

**Mode- and device-aware routing.** `X-Omnia-Mode` becomes a filter: `cpu` and `gpu` keep their
exact meaning for Omnia. In a cluster, labels generalise it: a request (or a token's policy) may
prefer `device=nvidia`, `node=...`, or `role=decode`. Absent a hint, today's default holds:
the mode already loaded, else GPU where installed, else CPU.

**SLO-aware routing.** A model profile may declare targets (TTFT, TPOT). The router predicts
TTFT on each candidate from its queued prefill tokens and recent prefill throughput, and TPOT
from its running batch, and either picks the candidate with the most headroom or rejects early.
This is a scorer plus a saturation detector, not a separate system.

**Interfaces**

- In: HTTP from clients.
- To coordinator: subscribe to the route table and load updates; `ensure(model_ref)` when no
  replica exists (the gateway then waits within `load_wait_seconds`).
- To replicas/agents: HTTP (the OpenAI-compatible engine API) with a request id header.
- Router plugin interface: `Filter.keep(request, candidates) -> candidates`,
  `Scorer.score(request, candidates) -> {replica: 0..1}`, `Picker.pick(scores) -> replica`,
  each reading a shared, read-only snapshot of replica attributes and metrics. A scorer with no
  evidence for a candidate returns a neutral middle score rather than zero, so a missing signal neither
  attracts nor repels traffic. Profiles are validated strictly (unknown plugin or field is an
  error); a profile that fails to build falls back to the default one and says so in a metric
  and the log, instead of stopping the server.
- Session affinity reads one canonical session header; the gateway maps the common client
  spellings onto it. It is the cache-affinity signal for engines that publish no KV events
  (llama.cpp, MLX).

**Evolution.** `Resolve` becomes the first filter. `ReplicaPool.pick()`'s "least loaded"
becomes the load scorer. `RequestQueue` and the pool's door stay in the gateway as the admission
stage. `StreamRelay` stays. `ScopePolicy`, `TokenStore` and `Lockout` stay in the gateway's
policy package.

**Since 0.12.0.** The pipeline runs in-process, per pool, in `router/` (a pure
package: stdlib, `core` and `client` only, layer rule L1), and only for a model whose
`[replicas."<id>"] max` is above 1; a pool of one replica picks exactly as before and never
parses a body. It ships filters `free_slot` (never queue behind a full replica while another has
a free slot) and `balanced` (drop a replica loaded more than `max(4, ⌈0.25 × least⌉)` above the
least loaded one, so one shared system prompt cannot pin all traffic to one replica), scorers
`load` (min-max over the gateway's own count), `prefix` (approximate, below) and `session`
(`X-Session-Id`, else the OpenAI `user` field, kept 10 minutes as a digest), and pickers
`max_score` (the weighted mean) and `round_robin`, each registered by name
(`@register_filter`, `@register_scorer`, `@register_picker`). `[routing]` holds every model's
profile and `[routing."<id>"]` overrides it key by key; the default is
`filters = ["free_slot", "balanced"]`, `scorers = { prefix = 2.0, session = 1.0, load = 1.0 }`,
`picker = "max_score"`. The prefix scorer reads the router's own memory of what it sent where:
chained hashes of the prompt's leading 512-character chunks per replica run (`<replica
id>/<generation>`, so a restarted replica starts empty), with no tokenizer and no KV events
(section 6.6). Each decision counts its reason (`only`, `room` (0.13.1), the narrowing filter, `tie`, the scorer
with the largest weighted margin, or the picker) in `omnia_infer_router_picks_total`, and the
predicted prefix hits in `omnia_infer_router_prefix_chunks_total` (section 6.9: a prediction,
kept apart from the engine's own counters). The saturation detector counts what the gateway
holds: a pool is saturated when every replica has `saturation_waiting` (8) requests waiting for
a slot. `saturation = "shadow"` (the default) counts and logs it; `"enforce"` answers `429` with
the existing code `queue_full`, `reason: "saturated"` and `Retry-After`, so no client changes.
The engine's own queue and KV use are not read per request; they arrive with the agents'
heartbeats (0.13, D12). Two deviations from the design above: ties go to the first candidate,
not a random one (deterministic, and 0.11's own behaviour); and a profile that cannot be built
(an unknown plugin or field) stops `serve` at start with a `config` error, like `[context]` and
`[replicas]`, instead of falling back to a default profile.

**Since 0.13.1.** Each replica keeps its own slots and its own 16-deep FIFO waiting room, and
the router never chooses a replica whose room is full while another replica's room has space
(D17): before any filter runs, the full ones are set aside (a decision that leaves one replica
counts the reason `room`). So a model answers `503 queue_full` only when every replica's room
is full, its total capacity. Before it, affinity could pick a full replica: with one shared
prompt, the `prefix` scorer kept sending requests to the replica that first saw it, and
`balanced` kept that replica within its slack (`max(4, ⌈0.25 × least⌉)` above the least loaded
one, so 4 to 5 requests) even with its room full and the other's still open, and the request
was refused (seen at 48 clients over 2 replicas). The saturation detector still judges every
replica, full or not, so `shadow` and `enforce` mean what they meant; a pool of one replica has
no router and is unchanged.

**Since 0.15.** The choice is `RouteChooser`'s (`router/chooser.py`), one per pool, over the
pool's route-table row and the gateway's own counts (`ReplicaCount`: load, waiting, a full
room): only `READY` replicas the gateway counts, in table order; none while the row drains (the
pool has already waited at its door); with no profile, the least loaded, ties to the first, the
body never read and nothing recorded; else the profile's `Router`, built once per profile and
rebuilt only when it changes, its affinity memory kept. A reader facing a profile it cannot
build (an unknown plugin from a newer coordinator, or no scorer above weight 0) falls back to
the default profile with one warning and counts it (`fallbacks`): section 6.2's original
design, for readers in other processes; the coordinator itself still refuses such a
`[routing]` at start. An oracle property test proves the choice is 0.14's over the same
candidates, and the decision vectors pin it for any reader (D21).

**Since 0.16 (D23).** With a `[tenants]` table every replica's waiting room is fair across
tenants (a tenant is a token's group, D22); without it the room is exactly the FIFO above, its
code untouched. A request enters its pool with a `Flow`: its tenant, its weight and its
priority class (`high`, `normal`, `low`), read from the tenant's terms at admission. Slots go
out by start-time fair queuing over tenants with one unit of cost per request (a request's start
tag is `max(V, its tenant's last finish tag)`, its finish tag `start + 1 / weight`, `V` the
start tag last served), and by strict priority across classes; a single tenant is served first
in, first out, exactly as before (an oracle property test). A free slot with nobody waiting is
taken at once, its tag still charged. A streamed reply keeps its slot until its last chunk,
not only until its headers (without tenancy a slot is freed at the headers, as before): an
engine such as vLLM answers a stream's headers at once and queues it inside, out of the
gateway's sight, so a slot freed there would let a noisy tenant fill the engine's own FIFO.
Held to the stream's end, a pool's slots match the engine's sequence limit and the room's
order decides when each stream starts (a relay its client left before the first chunk still
frees its slot, when it is collected). When a room is full, a newcomer of a higher class
displaces the youngest place of the lowest class (of the tenant holding most places there);
within its class it may displace only while it holds less than its weighted share of the room
(`depth · w / Σw` over the tenants there and itself) and another tenant holds more than its
own, whose youngest place it takes. The displaced request is answered `429 queue_full`,
`reason: "fair_share"`, `Retry-After: 5`. D17 holds per request: a room is "full for this
request" (`RequestQueue.full_for(flow)`) only when it is full and the newcomer may take no
place in it, and the router sets aside exactly those rooms, so the decision vectors stay valid
(`queue_full` is their input). A start waiter or a request held at a draining door takes a fair
place too; displacing it never cancels the start. The saturation detector stays tenant-blind: it
counts every waiting request, whatever its tenant (`serve` warns once when `enforce` meets
`[tenants]`). Fairness is per room, so a noisy tenant can still fill the rooms of other
replicas: a shared per-model room (late binding, not built in 0.18: D17) is the real fix.

**Since 0.17 (D25, D26).** For a pool whose engines publish KV events (vLLM with `max` above 1
and `[engines.vllm] kv_events = true`: opt-in, as the live check below did not pass its bar),
the `prefix` scorer is **precise**: it reads the engines' own
index (`router/memory/kv_index.py`, section 6.6) instead of the router's memory of where it sent a
prompt. A request reads as before; then, in `PoolAdmission.admit` (`admit_read`, for a request that
a gateway worker has read; an await, never inside `route()`), a prompt with at least one full
512-character chunk is tokenised by the least-loaded running replica's own `/tokenize` (the engine
renders the chat template exactly as the request will be; 100 ms bound, else approximate) and keyed
into 16-token blocks. When every candidate (after the full rooms and the filters) streams live events
at the request's block size, `prefix` is the tier-weighted share of the prompt's blocks a replica
holds as a leading run; otherwise, or for llama.cpp, MLX, a tokenize call that failed or a prompt
with non-text parts, it is 0.12's approximate scorer, unchanged. A precise pick counts the blocks it
predicts held (`omnia_infer_router_prefix_blocks_total`), notes the predicted cached tokens on the
request for the reply's reported ones, and adds the prompt's blocks to the chosen replica as
**speculative** entries for 10 s, so a burst sharing a new prefix follows the first pick before
any event arrives. A new scorer, `kv_room` (`1 - kv_usage`, the engine's own gauge from the
route table, 0.5 for a replica that has not said), weighs the engines' KV pressure; when no
candidate has a gauge it is left out of the totals altogether, so a pool on llama.cpp, a fake
engine or a desktop chooses exactly as 0.16 did (an oracle test). The default profile stays
0.16's, `scorers = { prefix = 2.0, session = 1.0, load = 1.0 }`: a replica must hold about half
the prompt to beat an idle peer, and a full hit loses to an idle peer once `balanced` drops it
(more than `max(4, 25%)` above the least loaded). `kv_room` is registered but weighs 0 unless a
profile names it: the live ablation (W1b, section 6.13) found 0.5 no better than 0 (hit rate
0.80 against 0.81, TTFT p50 1.58 s against 1.58 s), so it is not turned on by default.

**Since 0.18 (D27–D30).** The gateway has two shapes behind one `Gateway` interface
(`bootstrap/shapes/`), chosen once by `ServerRunner`. `[gateway] workers = 1` (the
default, `serve --workers 1`) is `SingleProcessGateway`: 0.17's one process, its answers byte for
byte 0.17's (a recorded session replayed as a golden, `test_single_identity.py`).
`[gateway] workers = N` (2 to 32) is `MultiProcessGateway`: the supervisor binds the public
socket once and shares it with N `omnia-infer gateway` processes (`gw-0` … `gw-{N-1}`; POSIX:
the descriptor inherited, `--listen-fd`; Windows: `socket.share` handed over in the
`Welcome`), so the kernel spreads connections over the workers on every OS (D28). A worker
holds the whole request path that costs CPU: TLS-free HTTP, auth and scopes, the tenant's quota
door (leased from the supervisor's ledger, D24), body parsing, tokenising (D26, from the
table's `tokenize_path`), the send to the engine and the stream relay. Everything else (admin,
`/metrics`, the routes that change state) is relayed to the supervisor unchanged.

*Admission stays central* (D29). Before each send a worker sends `Admit` (the model, the mode,
the tenant's flow, and the request's routing digest: its prefix chunk hashes, its session and,
once tokenised, its KV block keys) on its `omnia.gateway.v1` stream; the supervisor's
`AdmissionBroker` asks what one process asks, the `PoolAdmission`: `ModelManager.admit` →
`ReplicaPool.admit` (resolve, ensure a replica, the router, the fair rooms, displacement, the
saturation detector, the KV index's speculation), and answers `Admitted` with a ticket and the
replica's address, or `Refused` with the reason one process raises (the worker raises it as the
same exception, so the client sees the same status, body and `Retry-After`). The worker then
sends to the engine itself and reports `Release(ticket, outcome)` (and `StreamEnded` for a
stream that held its slot), so the slot frees exactly when it would in one process. A send that
never reached the engine is released `UNSENT` and asked for again, as one process asks again
after a replica that refused a connection. Since the supervisor decides in arrival order over
the same state, N workers decide as one process would for the same arrivals: fairness across
tenants, priority classes, displacement and quotas hold across workers, not per worker (a
500-case property test against the one-process oracle). What is per worker: the wrong-token
lockout (each worker counts its own clients' failures), and connections (the kernel spreads
them; a client's keep-alive connection stays on its worker).

*A worker's loss.* A worker that exits, or misses the supervisor's 1 s pings for 5 s (fenced,
killed), is started again after 1 s, doubling to 30 s while it keeps failing. The supervisor
releases every ticket it held at once (`AdmissionBroker.forget`), so the rooms and slots never
leak; its own clients' connections drop, and every other worker serves on (on Linux and macOS:
on Windows a worker killed while its overlapped accept is pending left the shared socket
refusing every process's accept until a restart, 0.18's known issue, fixed in 1.0 by binding the
socket again, below). A worker that connects
after the drain began is told to drain as it connects. On `SIGTERM` the
supervisor drains the workers first (each stops accepting, finishes what it holds, says `Bye`),
then stops its own server and the replicas.

**Since 0.19 (D31–D34).** The process that routes (the gateway in one process, the supervisor
with workers) tokenises prompts itself for a pool whose engines stream KV events, with the
model's own tokenizer and chat template (`router/prompts/`, the `[kv]` extra), in
tokenizer lanes of its own (section 6.6); the engine's `/tokenize` is the fallback (D26) for a
request the lanes cannot render, files not on this machine, or the extra not installed, and the
reference of a shadow check that turns local tokenising off for a model at its first difference.
`ReplicaPool.keyed` is the one place a request is keyed, in both shapes: a gateway worker no
longer tokenises but sends the request itself with its `Admit` (`prompt`), and the supervisor
keys it before admitting it, so a node-proxied replica routes precisely too (0.18's departure
lifted). A request's keys may be partial (an exact leading prefix, its prompt's tokens
estimated): `RouteRequest.total_blocks` (`max(len(blocks), prompt_tokens // block_tokens)`,
at most 2048) is what `prefix` divides by, which for a full keying is `len(blocks)` as before.
A new scorer, `kv_overlap` (D34), costs each candidate of a precise route Dynamo's way, `load
+ overlap_credit · (1 − held / total)`, the lowest scoring 1, and abstains on every other
route; `[routing] overlap_credit` (in (0, 1], 1 by default) travels in the route table.
Scorers are built by `Scorer.of(settings)` and asked `abstains(request, candidates, memory)`.
What is on by default did not change: `[engines.vllm] kv_events` stays opt-in, as its bars were
not all met (section 6.13: precise routing with the local tokenizer raised W1b′'s hit rate by
0.064 and its throughput by 8% over 0.18's approximate routing, but not its TTFT p50, 0.99×
against a 0.85× bar), and `kv_overlap` is registered at weight 0 (it won W2 by 23% on TTFT p50
but lost W1b′).

**Since 1.0 (D36, D37).** *Rolling recycle.* `POST /admin/gateway/recycle` (admin scope; `409
busy` while one runs or the server stops, `501 not_configured` with one process) replaces the
gateway workers one at a time with no request failed: slot `i`'s replacement starts under the
slot's other id (`gw-i` and `gw-(i+N)` take turns, so a replacement never shares a stream id
with the worker it replaces), and only once it says `Ready` (within 60 s, else the recycle stops
and the old worker stays) is the old one sent `Drain`. A draining worker stops accepting at once,
then waits (up to 5 s) for every connection it accepted to send its request before uvicorn's
shutdown, which would otherwise close a connection that had sent none yet. *Windows.* 0.18's
known issue had one cause: asyncio's Windows loop (the proactor) ties a socket to the completion
port of the first process that accepts on it, so on a shared socket only one worker ever accepts
(every other worker's first accept fails, `WinError 87`; it serves on what it holds, idle, and
never exits for it), and once that worker died no other process could accept. Since 1.0 the
supervisor rebinds there when any worker exits: it drains every worker, closes its copy, binds the
same address again (every 50 ms, up to 30 s) and starts N workers on the new socket (a bind that
fails for 30 s drains and exits 3, `PORT_IN_USE`, for the service manager); and a recycle there is
that rebind, as the acceptor's drain would leave the socket to nobody. More workers add no
throughput on Windows: they stand by (Q17). Fencing counts pongs only once a worker is ready,
never while the supervisor's own loop stalled, and after 15 s on Windows (5 s elsewhere). POSIX
keeps one restart per exit, and a worker that loses its listener there exits 4 and is started
again. *Merged metrics.* A
worker's counters and histograms survive its end: a draining worker sends its metrics unasked
just before `Bye` (`MetricsSnapshot`, call 0), what a gone worker last showed is kept and summed
in (`RetiredSums`; a recycled worker whose process has exited is forgotten only once its stream
said `Bye` or closed, so that last snapshot is read first), and a worker that misses a scrape shows its last answer, so no merged counter
goes down across a kill or a recycle. *Draining nodes.* A replica whose agent drains is never chosen (`ReplicaPool.retire`,
section 5.2).

**Since 1.1 (D44).** The gateway worker is replaceable, and replaced: `[gateway] worker = "go"`
starts N native workers (`native/go/gateway-worker`, Go's standard library only) in place of N
`omnia-infer gateway` processes, through `PROCESS.md`'s argv, environment and exit codes, with
no wire change. `MultiProcessGateway` depends only on one abstraction,
`GatewayWorker` (`gateway/workers/`): start, health, stop and recycle
are `PROCESS.md`'s, run alike by the fleet over the channel, so an implementation says only what
runs (its executable) and whether it can run here (`prepare`). `PythonGatewayWorker` is
omnia-infer's own; `GoGatewayWorker` is the pinned binary of this platform and this exact
version (an `[[artifact]]` row shipped in its platform's release kit, D39: the kit fetched once
into `<home>/bin/native/<version>/`, the binary extracted and verified by size and sha256, the
kit or the binary read first from `OMNIA_INFER_ARTIFACTS_DIR` on an offline host);
`CommandGatewayWorker` is the test command's. `GatewayWorkerSelector` chooses once: the test
command, else `OMNIA_INFER_GATEWAY_WORKER` (a knob of 1.1's `omnia_infer/envs.py`, read lazily,
a malformed value ignored), which wins over `[gateway] worker`; a native worker that
cannot be had falls back to the Python workers with one warning. The Go worker serves itself
what the Python worker relays as raw bytes (`POST /v1/chat/completions`, `/v1/completions`,
`/v1/audio/transcriptions`, `GET /health`) and relays everything else, including the routes whose
replies the Python worker re-encodes through its own schemas (embeddings, speech, images): the
supervisor's own copy of those routes answers them byte for byte as one process does. It reads
a body only where it decides exactly as FastAPI would (a JSON object of the strict schema; any
body FastAPI would coerce or refuse is the supervisor's to answer), parses and writes JSON with
Python's rules (insertion order and the last of a repeated key, Python's float repr, ASCII
escapes, lone surrogates as WTF-8: the engine gets the bytes the Python worker sends), keys D21's
canonical prompt text and the session digest itself (a body it cannot read as Python does goes
with no digest, counted in `omnia_infer_gateway_unread_prompts_total`), and leases quotas, checks
tokens, scopes and the lockout as the Python worker does. Two implementations of one request path
are kept in step by vectors, not by review: the HTTP transcripts of
`contracts/conformance/gateway/v1/http/` (status, the headers that matter and the body of every
reply, refusal, guard answer and relayed request, recorded through the Python worker) and metrics
parity (the same families, kinds, helps and label names after one session). On Windows the
worker adopts the shared socket with `WSASocketW` and accepts with blocking calls, waiting for
data with `WSAPoll` (a receive left pending at close is cancelled, and Windows resets such a
connection), and imports the socket again from its own handle when an import made while other
workers import theirs sees it unbound, so every worker accepts there: Q17's one-acceptor limit is the proactor's, not the
socket's. What stays per worker is as before (the lockout, keep-alive connections); a client gone
mid-admission is cancelled at the supervisor (`Cancel`), where the Python worker sends its
request anyway.

### 6.3 Coordinator: scheduling and placement across nodes

**Responsibilities**

- **Inventory.** The live cluster view: agents, slices, devices, free memory, eligibility under
  `exclusive`, engines prepared and weights present per node.
- **Placement.** Choose a seat for a new replica across all agents.
- **Room-making.** Unload idle LRU replicas, drain busy ones, never interrupt in-flight work.
- **Idle policy and autoscaling.** Scale a model to zero after its idle timeout (today's
  reaper), up when its replicas saturate, down when they idle.
- **Desired-state reconciliation.** Compare desired replicas with what agents report; issue
  `place`, `drain`, `unload` until they match.

**Placement, moved from one process to the cluster.** The rules of 0.8 are kept word for word;
they gain a node dimension:

| 0.8 rule | Cluster form |
|---|---|
| a. best fit on a held GPU | best fit over held GPUs on all agents; tie-break by **locality**: an agent that already has the weights on disk (no fetch), then one with fewer replicas of the same model (spread for availability) |
| b. a new GPU while fewer than `max_gpus` are held | `max_gpus` caps the GPUs held on every node together (D19, 0.14; desktop: unchanged meaning); a node limits itself with `--device` |
| c. unload LRU idle models | the same, per device; the coordinator knows idleness from heartbeats |
| d. bounded CPU offload | the agent reports host RAM; the offload decision uses that agent's RAM |
| e. FIFO waits and draining | one FIFO queue of pending loads **per device pool** (all GPUs of a kind); draining is a `drain` command; the wait wakes on events from agents, never by polling |
| `exclusive` | each agent reads its own process owners and reports eligibility per device; the coordinator never seats on an ineligible device |
| a model never spans GPUs | stays true for single-GPU engines; a replica with tensor parallelism asks for *k* GPUs on **one** agent (multi-node tensor/pipeline parallel is an engine concern, see 6.5) |

**As built in 0.14.** A model is placed on a node's device only if that node holds its engine
for the mode and its weights (`NodeAgent.accepts`, from the snapshot's `installed`); this host's
devices take anything (one home). A model's offload is bounded by the RAM of its seat's own
machine. When every GPU `max_gpus` lets the server hold is one the model may not take, a GPU
whose models are all idle gives its place up; while each has a busy one it is `engine_busy`, not
`in_use_by_another_user`. Locality as a tie-break and the flakiness score are
0.14.1's.

**Optimistic placement.** The coordinator plans from heartbeats that are up to a second old; the
agent re-checks free memory before launching and refuses rather than overcommit. A refused
`place` returns the seat to the pool and the coordinator tries the next candidate. This keeps the
coordinator simple and the agent safe.

**Sleep before unload.** Engines that can release GPU memory without exiting (vLLM's sleep
mode; kvcached's multi-model example puts idle engines to sleep the same way) give room-making a
cheaper step: *active → sleeping → unloaded*. A sleeping replica frees its KV cache (and, at the
deeper level, its weights) in seconds and wakes far faster than a cold start. Placement's step c
tries "put the LRU idle replica to sleep" before "unload it"; the idle reaper does the same with
a shorter timeout for sleep than for unload.

**Preemption.** Priorities extend the drain rule: a pending load of higher priority may drain an
idle-ish lower-priority replica first. In-flight requests are still never killed; preemption only
chooses *which* replica drains.

**Autoscaling.** Inputs: waiting requests per model, KV utilisation, queue time against the SLO,
and load cost (seconds to load, measured per model and device). A second replica is placed when
the model's replicas have been saturated for a window longer than its load cost; one is drained
when utilisation stays low for a longer window. Scale-to-zero is today's idle timeout. On
Kubernetes this policy can drive a scaler, or defer to one.

Reactive rules are the start. The step after is **capacity planning from measurements**:
`omnia-infer bench` produces, per (model, device, profile), the throughput a replica sustains
while meeting its SLO at a given prompt and output length. The planner matches the observed
workload conservatively (a measurement counts only if it was taken at prompt and output lengths
at least as large as the live ones), divides demand by a target utilisation below 1 (queueing
theory: latency grows sharply as a server approaches full utilisation, so headroom is planned,
not guessed), and picks the replica count, and the device and profile, of least cost. At the
scale of a few models a greedy choice is enough; a small integer program is the upgrade. Live
gateway metrics close the loop: the measured rate replaces the declared one.

**Failing well.** The coordinator reports *why* it could not act, with distinct reasons the
admin API shows: no measurements for this model, SLO infeasible on any device here, not enough
devices. When the planner fails it keeps the last good plan. A change of shape (a different
device or profile for a model) is **blue/green**: the new replicas must be ready before the old
ones drain. An agent whose devices fail health checks repeatedly gets a **flakiness score** that
lowers its placement preference, so a marginal node is used last rather than first. A per-model
**pause** switch freezes reconciliation for that model while an operator investigates, and each
model shows one "most relevant" diagnostic, not a wall of events.

**Interfaces**

- `NodeAgent` (section 5.2) to agents.
- Route table publication to gateways.
- `/admin` (through the gateway) for operators: status, models, warm, stop, settings.
- A `PlacementPolicy` plugin point (`seat(request, candidates) -> Seat | Wait`), with 0.8's
  rules as the default implementation.

**Evolution.** `Placement` moves almost unchanged; its inputs (`Device`, residents) come from the
agent inventory instead of local probes. `ModelManager` splits: its registry and route table go
to the coordinator, its `forward` goes to the gateway. `IdleReaper` becomes the scale-to-zero
rule of the autoscaler.

### 6.4 Node agent

**Responsibilities**

- Own one **slice** (one GPU, several GPUs, or the CPU) on one machine.
- Probe devices (today's `core/devices/probes/*`), read process owners for `exclusive`, report.
- Start replicas from a launch spec (today's `Engine.launch()` result), supervise their process
  trees, health-check them, stop them, and keep their run logs.
- Install engine envs and fetch weights on its own disk, verifying sha256, on command. An engine
  env is marked prepared only after a smoke check (its packages import, their versions match the
  lock), and the resolved pins are recorded next to it.
- Health-probe its devices, probing only idle ones so a check never competes with a model, and
  report repeated failures (they feed the coordinator's flakiness score).
- Proxy data traffic to its replicas (default data path), with a node credential.
- Scrape its engines' metrics and forward load gauges in heartbeats.

**Interfaces.** Implements `NodeAgent`; exposes a data port (phase 2+); talks to engines on
loopback only.

**Evolution.** `Worker`, `LocalProcessLauncher`, `ProcessTree`, `core/devices/*` and
`inference/install/*` move under the agent. The agent never imports the gateway's packages; the
existing layer tests gain a rule for it. The `omnia-infer agent --join <url>` command is new; on
a desktop the agent is constructed in-process by `serve`.

**Slices on one machine.** `serve` decides the agent layout:

- default (desktop, `--agents local`): one in-process agent owning the whole machine, which is
  0.8's behaviour;
- `--agents per-gpu` (0.13): one agent process per GPU plus one for the CPU ("virtual nodes");
  useful on a multi-GPU server for fault isolation and for testing. Each is `omnia-infer agent`
  started by `serve` with the run's secret in its environment; it takes no home lock;
- `--agents none` (0.14): coordinator and gateway only, waiting for remote agents (`[nodes]`
  required); `[nodes]` with `per-gpu` serves both.

**A node agent (0.14)** is the same `omnia-infer agent` with `--data-listen HOST:PORT`, its
proxy's address, and `--data-url`, `--tls-cert`/`--tls-key`, `--ca`, `--token-file`,
`--models-dir` and repeated `--slice` (`PROCESS.md`). Its `--coordinator` is the gateway's
`[nodes]` listener (`--join` was the plan's name; the contract kept `--coordinator`). It reports
what its own home holds, runs each launch with its own folders, and writes down its engines to
end those its last run left.

`serve --gpus I[,J...]` names the GPUs this server may use, in every layout (a probe's
`indices`): an operator pins cards on a shared box with it.

### 6.5 Replica runtime

**Responsibilities.** Run one model in one engine and expose the engine's own OpenAI-compatible
server (llama.cpp, vLLM, MLX) or a worker of ours (every other kind).

**An engine is one folder, `engines/<kind>/backends/<name>/`, with two halves.** `engine.py` is
what the server knows of it: where it runs, what it installs, how it starts. `worker/` runs in the
engine's own environment, where the engine's package is. Neither can import the other. They meet in
the command line `launch()` writes, and over HTTP:

<!-- drawn from the code: halves -->
```mermaid
flowchart TB
    subgraph server["the server's Python"]
        engine["<b>FasterWhisperEngine</b><br/>faster_whisper/engine.py"]
        gateway["gateway"]
    end
    subgraph worker["the engine's environment"]
        run["worker/run.py"]
        half["<b>FasterWhisperRecogniser</b><br/>faster_whisper/worker/recogniser.py"]
    end
    engine -->|"launch(): python -m omnia_infer.engines.worker<br/>stt.backends.faster_whisper.worker:FasterWhisperRecogniser<br/>--model-id --model-dir --settings --host --port"| run
    run -->|"load(), then api()"| half
    gateway -->|"a request, over HTTP"| half
```

An engine that brings a server of its own (those that write text) has no `worker/`: its `launch()`
starts that server.

**The server's half.** A box is a parent: its file, what it does for the engines that extend it,
and what they still have to write. A rounded one is an engine, with what it answers otherwise than
its parent. All of them have a `label` and a table of `builds`.

<!-- drawn from the code: server -->
```mermaid
flowchart LR
    TextEngine["<b>TextEngine</b><br/>text/base.py<br/>Text in, text out: how long a request may be, and what its cache takes.<br/><i>to write: launch</i>"]
    Engine["<b>Engine</b><br/>base.py<br/>One way of running models of one kind: what it runs on, what it installs, how it starts.<br/><i>to write: kind, launch</i>"]
    VllmServerEngine["<b>VllmServerEngine</b><br/>text/vllm_server/base.py<br/>vLLM's own server: its command, how many requests it batches, where it says its load.<br/><i>to write: default_max_num_seqs, launch</i>"]
    SpeechToTextEngine["<b>SpeechToTextEngine</b><br/>stt/base.py<br/>Speech in, text out: the model's folder, its language, and how a live stream is decoded.<br/><i>to write: worker</i>"]
    WorkerEngine["<b>WorkerEngine</b><br/>base.py<br/>An engine served by a worker of ours: its command line, settings and environment.<br/><i>to write: kind, worker</i>"]
    TextToSpeechEngine["<b>TextToSpeechEngine</b><br/>tts/base.py<br/>Text in, speech out.<br/><i>to write: worker</i>"]
    EmbeddingEngine["<b>EmbeddingEngine</b><br/>embeddings/base.py<br/>Texts in, vectors out.<br/><i>to write: worker</i>"]
    ImageEngine["<b>ImageEngine</b><br/>image/base.py<br/>Words in, a picture out.<br/><i>to write: worker</i>"]
    OcrEngine["<b>OcrEngine</b><br/>ocr/base.py<br/>A page's image in, its text and layout out.<br/><i>to write: worker</i>"]
    VoiceActivityEngine["<b>VoiceActivityEngine</b><br/>vad/base.py<br/>A live recording in, where it is speech out.<br/><i>to write: worker</i>"]
    LlamaCppEngine(["<b>LlamaCppEngine</b><br/>can_offload, offloaded, sequence_limit, context_tokens, unused_context, trained_context, kv_cache_mib, catalog_options"])
    MlxEngine(["<b>MlxEngine</b><br/>catalog_options"])
    VllmEngine(["<b>VllmEngine</b><br/>publishes_kv_events, local_tokenizer, can_offload, unused_context, offloaded"])
    VllmMetalEngine(["<b>VllmMetalEngine</b><br/>fitted, kv_cache_mib, unused_context"])
    FasterWhisperEngine(["<b>FasterWhisperEngine</b><br/>worker_settings"])
    MlxWhisperEngine(["<b>MlxWhisperEngine</b>"])
    NemoEngine(["<b>NemoEngine</b>"])
    ParakeetMlxEngine(["<b>ParakeetMlxEngine</b>"])
    SherpaOnnxEngine(["<b>SherpaOnnxEngine</b>"])
    TinyAsrEngine(["<b>TinyAsrEngine</b>"])
    Wav2Vec2OnnxEngine(["<b>Wav2Vec2OnnxEngine</b><br/>catalog_options, worker_settings"])
    KokoroEngine(["<b>KokoroEngine</b>"])
    PiperEngine(["<b>PiperEngine</b>"])
    VieneuEngine(["<b>VieneuEngine</b>"])
    SentenceOnnxEngine(["<b>SentenceOnnxEngine</b>"])
    DiffusersEngine(["<b>DiffusersEngine</b><br/>catalog_options, weights_dir, worker_settings, worker_env"])
    AppleVisionEngine(["<b>AppleVisionEngine</b>"])
    RapidOcrEngine(["<b>RapidOcrEngine</b>"])
    SileroEngine(["<b>SileroEngine</b>"])
    TextEngine --- LlamaCppEngine
    TextEngine --- MlxEngine
    TextEngine --- VllmServerEngine
    Engine --- TextEngine
    Engine --- WorkerEngine
    VllmServerEngine --- VllmEngine
    VllmServerEngine --- VllmMetalEngine
    SpeechToTextEngine --- FasterWhisperEngine
    SpeechToTextEngine --- MlxWhisperEngine
    SpeechToTextEngine --- NemoEngine
    SpeechToTextEngine --- ParakeetMlxEngine
    SpeechToTextEngine --- SherpaOnnxEngine
    SpeechToTextEngine --- TinyAsrEngine
    SpeechToTextEngine --- Wav2Vec2OnnxEngine
    WorkerEngine --- SpeechToTextEngine
    WorkerEngine --- TextToSpeechEngine
    WorkerEngine --- EmbeddingEngine
    WorkerEngine --- ImageEngine
    WorkerEngine --- OcrEngine
    WorkerEngine --- VoiceActivityEngine
    TextToSpeechEngine --- KokoroEngine
    TextToSpeechEngine --- PiperEngine
    TextToSpeechEngine --- VieneuEngine
    EmbeddingEngine --- SentenceOnnxEngine
    ImageEngine --- DiffusersEngine
    OcrEngine --- AppleVisionEngine
    OcrEngine --- RapidOcrEngine
    VoiceActivityEngine --- SileroEngine
```

**The worker's half,** drawn the same way:

<!-- drawn from the code: workers -->
```mermaid
flowchart LR
    WhisperRecogniser["<b>WhisperRecogniser</b><br/>stt/worker/whisper/base.py<br/>Whisper's segments, prompts, and scores of candidate transcripts.<br/><i>to write: detect, encode, load, multilingual, probabilities, recognise</i>"]
    Recogniser["<b>Recogniser</b><br/>stt/worker/base.py<br/>Decodes a recording or a live stream, and writes the reply in the format asked for.<br/><i>to write: load, recognise</i>"]
    EngineWorker["<b>EngineWorker</b><br/>worker/base.py<br/>One model in one process, loaded once.<br/><i>to write: api, load</i>"]
    PieceRecogniser["<b>PieceRecogniser</b><br/>stt/worker/pieces/base.py<br/>Cuts a long recording where it is silent, and puts what an engine hears together again.<br/><i>to write: hear, load, piece_seconds</i>"]
    Synthesizer["<b>Synthesizer</b><br/>tts/worker/base.py<br/>Finds the voice asked for, and makes a sound file of the samples an engine speaks.<br/><i>to write: load, sample_rate, speak</i>"]
    Embedder["<b>Embedder</b><br/>embeddings/worker/base.py<br/>Takes one text or many, and sends an engine's vectors in their order.<br/><i>to write: embed, load</i>"]
    ImageGenerator["<b>ImageGenerator</b><br/>image/worker/base.py<br/>Checks the size asked for, and sends the picture an engine makes as a PNG.<br/><i>to write: generate, load</i>"]
    PageReader["<b>PageReader</b><br/>ocr/worker/base.py<br/>Opens the picture or the PDF, and puts the lines an engine reads into blocks.<br/><i>to write: load, read</i>"]
    VoiceDetector["<b>VoiceDetector</b><br/>vad/worker/base.py<br/>Takes the live sound at any rate, and hands it to an engine window by window.<br/><i>to write: listen, load</i>"]
    FasterWhisperRecogniser(["<b>FasterWhisperRecogniser</b><br/>describe, samples_of"])
    MlxWhisperRecogniser(["<b>MlxWhisperRecogniser</b><br/>describe"])
    NemoRecogniser(["<b>NemoRecogniser</b><br/>describe, native_streamer"])
    ParakeetMlxRecogniser(["<b>ParakeetMlxRecogniser</b><br/>native_streamer, describe"])
    SherpaOnnxRecogniser(["<b>SherpaOnnxRecogniser</b><br/>word_timestamps, describe"])
    TinyAsrRecogniser(["<b>TinyAsrRecogniser</b><br/>describe"])
    Wav2Vec2PhonemeRecogniser(["<b>Wav2Vec2PhonemeRecogniser</b><br/>word_timestamps, describe, reply, score"])
    KokoroSynthesizer(["<b>KokoroSynthesizer</b>"])
    PiperSynthesizer(["<b>PiperSynthesizer</b>"])
    VieneuSynthesizer(["<b>VieneuSynthesizer</b><br/>voice_for"])
    SentenceEmbedder(["<b>SentenceEmbedder</b>"])
    DiffusersGenerator(["<b>DiffusersGenerator</b><br/>describe"])
    AppleVisionReader(["<b>AppleVisionReader</b>"])
    RapidOcrReader(["<b>RapidOcrReader</b>"])
    SileroDetector(["<b>SileroDetector</b>"])
    WhisperRecogniser --- FasterWhisperRecogniser
    WhisperRecogniser --- MlxWhisperRecogniser
    Recogniser --- WhisperRecogniser
    Recogniser --- NemoRecogniser
    Recogniser --- PieceRecogniser
    Recogniser --- TinyAsrRecogniser
    Recogniser --- Wav2Vec2PhonemeRecogniser
    EngineWorker --- Recogniser
    EngineWorker --- Synthesizer
    EngineWorker --- Embedder
    EngineWorker --- ImageGenerator
    EngineWorker --- PageReader
    EngineWorker --- VoiceDetector
    PieceRecogniser --- ParakeetMlxRecogniser
    PieceRecogniser --- SherpaOnnxRecogniser
    Synthesizer --- KokoroSynthesizer
    Synthesizer --- PiperSynthesizer
    Synthesizer --- VieneuSynthesizer
    Embedder --- SentenceEmbedder
    ImageGenerator --- DiffusersGenerator
    PageReader --- AppleVisionReader
    PageReader --- RapidOcrReader
    VoiceDetector --- SileroDetector
```

What several engines need stands once: in the parent they extend, or in a part beside it that is
named for what it does (`engines/worker/runtimes/onnx.py`, `engines/stt/worker/streaming/`). What one engine
needs lies in its folder. So a new engine is one new folder: `tests/engines/test_registry.py` lays a
made-up one of every kind into a copy of the package and serves with it. A test draws the three
pictures from the code, and fails when they are behind it.

**Capabilities.** The server's half also declares what the router and the coordinator read of it:

| Capability | Used by | Example |
|---|---|---|
| `batching` (continuous, slots, none) and the admission limit it implies | gateway admission | vLLM/SGLang: continuous, admit many; llama.cpp: `-np` slots; diffusers: one |
| `metrics` (where and which gauges) | router scorers, autoscaler | vLLM and SGLang export Prometheus gauges for running/waiting requests and KV usage |
| `kv_events` | KV block index | vLLM can publish block stored/removed events |
| `prefix_cache` | prefix scorer | vLLM automatic prefix caching, SGLang RadixAttention, llama.cpp slot reuse |
| `kv_connector` | P/D, KV tiers | vLLM's KV connector interface (NIXL, LMCache, Mooncake back ends) |
| `offload` | placement step d | llama.cpp GPU layers, vLLM CPU offload |
| `sleep` / fast reload | room-making | engines that can release GPU memory without exiting |
| `parallelism` | placement | tensor parallel degree *k*: ask for *k* GPUs on one agent |
| `speculative` | profile options | draft model, n-gram, EAGLE-style heads |

**The adapter contract an agent relies on** is small, so a fake engine can implement it for
tests: *ready?*, *which models do you serve?*, *generate* (streaming; cancelling the stream aborts
the request in the engine, so a client that goes away frees its slot), *health*, *metrics*, and a
*drain timeout* honoured on SIGTERM (finish in-flight requests, then exit). Engines that already
serve OpenAI-compatible HTTP satisfy it through their own server; the stdlib workers satisfy it
through `engines/worker/server.py`.

**Launch profiles are layered.** What a replica is started with is merged from three layers, in
a fixed order: the **engine base** (the engine's env, its argv template, its shutdown policy:
today's `Engine` and lock files), the **model and device profile** (the engine options that suit
this model on this kind of device: context length, memory fraction, parallelism, quantisation,
speculative settings), and the **local override** (`[engines.<engine>]` and a hand `[[models]]`
entry's options, as today). The merged result, the exact argv and environment, is shown by
`/admin` for each loaded replica, so "what is this model really running with?" never needs a
shell. Profiles shipped in the catalog are immutable once released: a change is a new profile
with a new version, so a deployment never changes under an operator's feet.

**Engines run offline.** Every engine is started against weights the agent has already verified,
with the Hugging Face hub in offline mode (`HF_HUB_OFFLINE=1`) and its cache pointed at the
models folder, so a start never downloads anything and a network outage never fails a load.

**Continuous batching** belongs to the engine. The design's job is to stop throttling it: an
engine that batches declares so, and the gateway admits up to a limit derived from the engine's
own configuration (for vLLM, its maximum number of sequences), keeping the waiting room in front
of it bounded.

**Prefill/decode disaggregation.** Prefill is compute-bound and decode is memory-bound; running
them on separate replicas lets each be sized and batched for its phase, at the price of moving
the KV cache between them. The design follows the pattern used by llm-d and vLLM:

1. the router picks a **decode** replica first;
2. a decider checks whether a separate prefill pays (prompt long enough, and not already mostly
   cached on the decode replica);
3. if so it picks a **prefill** replica and passes it to the decode side;
4. the decode side (the agent's proxy, or a sidecar) sends the prompt to prefill with one output
   token, receives KV transfer parameters, and runs decode, pulling KV through the engine's
   connector (NIXL over RDMA or TCP, or a shared store such as Mooncake or LMCache).

```mermaid
sequenceDiagram
    participant C as client
    participant G as gateway / router
    participant D as decode replica (via agent)
    participant P as prefill replica
    C->>G: chat request
    G->>G: pick decode replica, then decide: prefill elsewhere?
    G->>D: request + chosen prefill replica
    D->>P: prompt, max_tokens = 1
    P-->>D: KV transfer parameters
    D->>P: read KV blocks (engine connector)
    D-->>G: streamed tokens
    G-->>C: streamed tokens
```

Roles are replica attributes (`role=prefill|decode|both`), set at placement. Disaggregation is
opt-in per model profile, falls back to "both" when one role has no replica, and is a late
milestone: on one GPU it only costs. vLLM's own documentation is explicit that disaggregation
tunes TTFT and inter-token latency separately rather than raising throughput, so a profile turns
it on only when `bench` shows the latency gain for that workload. Rules that keep it safe:

- **Check compatibility before pairing.** Two replicas exchange KV only if their model, dtype,
  attention type, head layout and block size agree; the coordinator checks this from the
  replicas' reported capabilities when it registers them, and refuses the pairing loudly.
- **Transfer parameters are part of the protocol.** The prefill side returns explicit KV
  transfer parameters; if they are missing, the request fails with a clear error rather than
  silently running a full prefill on the decode replica (which would hide a broken setup behind
  slower answers).
- **"Received" is not "ready".** A handoff reports *reserved → bytes received → ready on the
  device → failed* as separate events; decode starts only at *ready*.
- **Keep transfer code out of the engine process** where the connector allows it (a sidecar or
  the agent), so a transfer failure cannot take the engine down with it.
- **Decide by the time until decode can start**, measured end to end, not by raw link bandwidth.

Splitting **one long prompt's prefill across several GPUs** (sequence or context parallelism,
for example ring attention) is the remaining lever when a single prompt's TTFT misses its SLO
even on an idle replica. It is engine territory, gains only above a prompt length that has to be
measured, and stays out of scope until a workload needs it.

**Speculative decoding** is an engine option (draft model, n-gram lookup, EAGLE-style heads),
exposed as a per-model profile setting and measured with the benchmark harness; the coordinator
only needs to know that a draft model adds memory to the replica's requirement.

**Multi-GPU and multi-node parallelism** (tensor, pipeline, data, expert) is the engine's own
business (vLLM, SGLang). A replica asks for *k* devices; the first version keeps them on one
agent; a replica spanning agents (multi-node tensor/pipeline parallel) is an open question.

**Evolution.** `engines/*` stays. A new `engines/text/backends/sglang/` is an engine like any
other. The worker API (`engines/worker/server.py`) gains `/metrics` so non-LLM engines
report load the same way.

*As built in 0.17:* two capabilities are real. `kv_events`: `TextEngine.publishes_kv_events`
(vLLM only); with its `kv_events` option on, a vLLM launch passes `--enable-prefix-caching`,
`--enable-prompt-tokens-details` and `--kv-events-config` (ZeroMQ, a loopback endpoint of its
own), and carries `WorkerLaunch.kv_events` (`EngineKvEvents`: the endpoint, the format `vllm`,
the topic, and `/tokenize`) across the agent protocol (`agent.v1` field 8). `prefix_cache`: the
engine's automatic prefix caching, reported per request as `usage.prompt_tokens_details.
cached_tokens` and in aggregate as `vllm:prefix_cache_{queries,hits}_total`. A port the KV
endpoint needs is checked like the engine's own (`PORT_IN_USE`).

*Mac engines measured (1.1, D42).* A Mac's GPU has three text engines: llama.cpp (Metal),
MLX (`mlx_lm.server`) and vllm-metal (vLLM through the vLLM project's Metal plugin, v0.35.0:
vLLM's API server, scheduler and paged KV over mlx-lm's layers). `scripts/bench/mac_engines.py`
measured them on Qwen3 4B through the gateway, each engine named alone in `[backends]`: llama.cpp
on the Q4_K_M GGUF, MLX and vllm-metal on the same MLX 4-bit export (group 64; vllm-metal loads
it as is), 256 tokens a request with `--ignore-eos`, at 1, 4, 8 and 16 streams, three rounds
with the engines' order rotated. The M4 16 GB was shared with other work throughout (another
GPU benchmark among it), so the figures below are medians with their range over the rounds,
and the comparisons are same-round ratios:

| Engine | Streams | Decode tok/s per stream | Total tok/s | TTFT p50 / p99 ms | Peak memory MiB | Efficiency |
|---|---|---|---|---|---|---|
| llama.cpp | 1 | 25.2 (21.6-26.4) | 24.4 | 50 / 59 | 3721 | 0.67 |
| MLX | 1 | 30.8 (29.8-41.0) | 30.1 | 176 / 365 | 2631 | 0.75 |
| vllm-metal | 1 | 34.7 (32.9-40.7) | 32.7 | 139 / 443 | 4125 | 0.84 |
| llama.cpp | 4 | 12.7 | 50.1 (42.6-51.4) | 214 / 1240 | 3729 | 0.34 |
| MLX | 4 | 13.7 | 51.9 (47.8-63.9) | 777 / 2347 | 4675 | 0.33 |
| vllm-metal | 4 | 19.0 | 73.5 (65.0-116.9) | 451 / 637 | 4104 | 0.46 |
| llama.cpp | 8 | 12.9 | 49.6 (48.6-51.7) | 19913 / 23998 | 3690 | 0.34 |
| MLX | 8 | 5.9 | 44.4 (28.0-57.2) | 1105 / 4990 | 10396 | 0.14 |
| vllm-metal | 8 | 18.8 | 142.7 (120.8-220.3) | 704 / 1238 | 4490 | 0.46 |
| llama.cpp | 16 | 13.0 | 48.5 (45.4-51.9) | 57606 / 69749 | 3700 | 0.34 |
| MLX (48 of 96 failed) | 16 | 6.0 | 37.3 (37.2-42.3) | 5000 / 9968 | 11125 | 0.14 |
| vllm-metal | 16 | 10.8 | 165.6 (152.9-245.0) | 1213 / 1880 | 4721 | 0.26 |

Efficiency is the per-stream rate over the roofline rate `SpeedEstimator.ideal` gives that
variant on an M4 (120 GB/s over every weight byte plus the window's KV; a decode reads the
embedding table one row at a time, so a quiet machine can pass 1.0: a quieter smoke run gave
0.92, 0.99 and 1.03). Same-round ratios: at one stream vllm-metal decodes 1.11x MLX (1.32, 0.85,
1.11) and 1.52x llama.cpp (1.38-1.54), MLX 1.38x llama.cpp; at 8 streams vllm-metal serves 2.88x
llama.cpp's total (2.48-4.26) and 2.72x MLX's, with a TTFT p99 a twentieth of llama.cpp's
(whose slots leave the rest queued at the gateway). Start to first answer, the wait after an idle
unload: llama.cpp 5.1 s, MLX 5.6 s, vllm-metal 25.0 s (23.1-34.4: it imports torch and vLLM).
The catalog order on a Mac's GPU follows (D42): vllm-metal, then llama.cpp, then MLX.

**Speech models on a Mac, measured (1.2).** `scripts/bench/stt_models.py` on an M4 with 16 GB,
macOS 15: 24 single words and 6 sentences read by three of the Mac's own voices (Samantha,
Daniel, Karen), two runs, and a 30 s and a 90 s take for memory; "words" is the share of single
words heard exactly, WER over the sentences, PER the phoneme error rate of the sounds model
against espeak-ng's reference. Latency is the p50 of one short take on a loaded model; peak is the
worker's `phys_footprint_peak` (load, both long takes); the need is peak × 1.15 rounded up to
100 MiB. Budgets are half of RAM: 8192 MiB on 16 GB, 4096 on 8 GB; every variant fits both.

| Variant | Mode | Words | Words with prompt | WER | PER | p50 | Peak MiB | Needs MiB |
|---|---|---|---|---|---|---|---|---|
| whisper-small.en (MLX) | GPU | 61% | 94% | 2% | | 0.46 s | 1649 | 1900 |
| parakeet-tdt-0.6b-v3 (sherpa-onnx int8) | CPU | 65% | | 0% | | 0.03 s | 1841 | 2200 |
| parakeet-tdt-0.6b-v3 (MLX) | GPU | 63% | | 0% | | 0.10 s | 2537 | 3000 |
| parakeet-tdt-0.6b-v2 (sherpa-onnx int8) | CPU | 51% | | 2% | | 0.04 s | 1779 | 2100 |
| parakeet-tdt-0.6b-v2 (MLX) | GPU | 53% | | 2% | | 0.10 s | 2552 | 3000 |
| distil-whisper-large-v3 (MLX) | GPU | 71% | 69% | 2% | | 3.06 s | 2415 | 2800 |
| distil-whisper-medium.en (CT2) | CPU | 73% | 57% | 3% | | 3.89 s | 1076 | 1300 |
| distil-whisper-medium.en (MLX) | GPU | 71% | 25% | 3% | | 1.66 s | 1902 | 2200 |
| distil-whisper-small.en (CT2) | CPU | 65% | 71% | 5% | | 1.18 s | 553 | 700 |
| moonshine-base (sherpa-onnx int8) | CPU | 31% | | 4% | | 0.03 s | 581 | 700 |
| moonshine-tiny (sherpa-onnx int8) | CPU | 25% | | 8% | | 0.02 s | 406 | 500 |
| wav2vec2-phonemes-large (ONNX uint8) | CPU | | | | 40% | 0.15 s | 1200 | 1400 |

Single words are the hard case (no sentence around them to guess from); the expected answer as a
prompt fixes most of them for Whisper, while it makes Distil medium.en loop on long audio, so only
the Whisper models and Distil small.en advertise `prompt`. The defaults Omnia's guides recommend
follow from the table: `whisper-small.en` for Voice Answer's short answers (with the prompt),
Parakeet v3 on the CPU for whole sentences and for a check that must not be biased, and
`wav2vec2-phonemes-large` for the Pronunciation check's Sounds mode. The smaller gruut-trained
sounds model measured PER 60% at the same peak (1224 MiB) and is not offered.

### 6.6 KV cache management

**Responsibilities.** Make a prompt's already-computed KV reusable: within a replica, across
replicas of the same model, and across memory tiers.

**Within a replica** (engine-owned): paged KV blocks, prefix caching keyed by a hash of each
block's tokens chained to its parent (vLLM), or a radix tree of token prefixes (SGLang).

**Across tiers** (engine plus a KV library):

| Tier | Latency | Capacity | Mechanism |
|---|---|---|---|
| GPU HBM | fastest | smallest | engine paged cache |
| CPU DRAM | PCIe copy | 10x | engine CPU swap / offload connector (LMCache CPU back end) |
| Local disk (NVMe) | ms | 100x | LMCache local disk back end |
| Remote (peer node, shared store) | network | cluster | LMCache remote / peer-to-peer, Mooncake store over RDMA or TCP |

The design does not implement a KV store. It **configures** an engine's KV connector per model
profile (`kv_tiers = ["gpu", "cpu", "disk"]`) and accounts for it: CPU and disk tiers consume the
agent's RAM and disk, which placement must count.

**Across replicas: cache-aware routing.**

1. Engines publish **KV events** (block stored, block removed) for their prefix cache.
2. The router keeps a **KV block index**: block hash → replicas holding it (and in which tier).
3. For a request, the router tokenises the prompt (or uses an approximate character-block hash
   when the tokenizer is not available), splits it into blocks of the engine's block size,
   hashes them the same way the engine does, and scores each candidate by its longest run of
   leading blocks it already holds.
4. The prefix score is combined with load: a replica that holds the prefix but has a long queue
   loses to an empty one once the queued prefill outweighs the saved prefill.
5. Right after a pick, the router adds **speculative** index entries for the blocks it expects
   the chosen replica to store, with a short expiry, and promotes them when the engine's event
   confirms them (the llm-d KV indexer does this). Without them, a burst of requests sharing a
   new prefix scatters across replicas before the first event arrives.

Details that matter: block keys are a chained hash (parent, tokens, extras), seeded with the
model, with LoRA adapter, image hashes and a tenant salt folded into the extras so cache entries
never match across adapters or tenants; only **contiguous** leading blocks count (a block held
without its predecessors saves nothing); a hit in a slower tier is worth less than one in GPU
memory; and the block size is taken from what the replicas report rather than configured by
hand, so the router's hashing cannot drift from the engine's. A replica that restarts or unloads
drops all its entries at once.

An **approximate** variant needs no engine events: the router remembers which replica it sent
each prefix to. It is cheaper, works with llama.cpp and MLX, and is the first step; the
**precise** variant follows when vLLM or SGLang replicas exist in numbers.

**Prefix sharing across replicas** (a replica pulling another's KV from its CPU tier or a shared
store instead of recomputing) is a KV-library feature (LMCache peer-to-peer, Mooncake store),
enabled per profile once the network makes it faster than recomputation.

**GPU memory elasticity.** Today's packing reserves each model's whole requirement. Elastic KV
memory (virtual memory for the KV cache, so several engines on one GPU grow and shrink their KV
on demand, as kvcached does for vLLM and SGLang) would let more models share a GPU without
reserving their peak. It fits the placement model as a different `required_mib` (weights plus a
KV floor) and is worth an experiment on the desktop, where many small models share one card.

**Evolution.** New: the KV block index and prefix scorers in the router; KV tier options in the
engine options for vLLM; placement counting host RAM and disk used by KV tiers.

*As built in 0.17 (D25, D26):*

- **Keys.** Omnia keys a block itself, from its token ids (`core/contracts/kv/keys.py`, `core/kv_keys/`,
  `contracts/omnia/kv/v1/kv.proto`): `seed = blake2b-64("omnia.kv.v1" 0x1f model 0x1f
  block_tokens)`, then each full block's key is `blake2b-64(parent ++ its ids as uint32 LE)`.
  The gateway never reproduces an engine's own hashes, which change with its version and seed.
- **The relay.** The engine (vLLM 0.16) publishes `BlockStored`, `BlockRemoved` and
  `AllBlocksCleared` as MessagePack batches on a ZeroMQ PUB socket; on a plain loopback address
  vLLM's publisher *connects*, so the agent listens there (ZMTP 3.0 and MessagePack on the
  standard library, no thread, `agent/kv/`). Once a run is READY, its agent (`KvRelay`, in
  every agent process, and in process for the desktop's `LocalAgent`) reads each message, maps
  each engine hash to omnia's key (`KvKeyer`: a FIFO map of 131,072 entries per run, never pruned
  on removal so a later chain finds its parent; a block with an unknown parent, a LoRA adapter
  or a partial block is dropped and counted), and posts `omnia.kv.v1` batches to
  `/omnia.kv.v1.KvEvents/Publish` every 100 ms or at 4,096 events (1 MiB). The first message,
  a reconnect, a sequence gap or a payload that cannot be read makes the next batch carry
  `reset`; a stale epoch answers `reregister`, which resets every stream.
- **The index.** `KvFeed` applies each run's events to its pool's `KvBlockIndex` (held in the
  router's `AffinityMemory`): per run, the keys held and the media each is held in (131,072,
  FIFO beyond), speculative keys (16,384, 10 s each) and whether its stream is live; a node's
  credential reaches only its own node's replicas. The pool keeps it to its running or starting
  runs; a restart is a new generation, a new key and a new reset. Bound: `max_replicas ×
  147,456` entries a pool.
- **Two implementations (1.1, D43).** The keys, the runs inside each pool's `KvBlockIndex` and
  the agent's `KvKeyer` map sit behind one ABC, `core/kv_keys`'s `KvKeys`: `PythonKvKeys`
  (omnia-infer's own code, the oracle) and `RustKvKeys` (the `omnia-infer-kv` wheel,
  `native/rust/kv-keys`, Rust through PyO3), chosen by `KvKeysSelector` from
  `OMNIA_INFER_KV_KEYS` (`auto`, the default, takes Rust when the wheel imports). They decide
  the same. A lane answers its keys packed (8 big-endian bytes each), which reach the Rust index
  unconverted; `omnia_infer_kv_implementation_info` says which implementation a process runs.
- **Speculation, tiers.** A precise pick adds the request's blocks to the chosen run for 10 s,
  confirmed by its store. A block held on the CPU counts 0.5, on disk 0.25. The CPU tier is
  vLLM's own native offloading (`[engines.vllm] kv_cpu_gib`, `--kv-offloading-size`): the launch
  says its host RAM (`WorkerLaunch.host_mib`, `agent.v1` field 9) and an agent refuses a start
  when its host has less free (`INSUFFICIENT_MEMORY`); placement does not plan for it yet. The
  disk tier needs LMCache (compiled, not in the engine lock) and is not built.
- **Tenants.** The index is tenant-blind, as the engine's cache is (section 10, question 8).
- **llama.cpp and MLX** publish no events; their pools keep the approximate scorer and session
  affinity.

*As built in 0.19 (D31–D33):*

- **The files.** A pool whose engines stream KV events finds its model's tokenizer on the routing
  process's machine (`TokenizerFiles`): the weights directory a catalog pick is served from, else
  the Hugging Face cache's snapshot at `refs/main` for a hand config's repo id. They are
  fingerprinted by each file's path, size and modification time (nothing hashed on the loop), so
  a changed tokenizer is a new namespace at the next pool build. Not used: a launch with
  `--chat-template`, `--tokenizer`, `--tokenizer-mode`, `--revision` or `--tokenizer-revision`,
  a processor's files (a multimodal model), or `[engines.vllm] local_tokenizer = false`.
- **The render** (`ChatTemplate`, D32): the request's `/tokenize` body (the same `TokenizeCall`
  the engine would be asked) rendered as vLLM 0.16 renders it through transformers 4.57.
  Verified by template vectors from vLLM's own code (four public families, CI), tokenizer
  vectors recorded live (three families), and the shadow check at run time.
- **The PrefixStore** (D33): each lane's exact cache of encoded prompt segments, a segment
  ending right after a special token; a rest over 4096 characters that the store could cache is
  answered *partial* (the cached prefix's full blocks, its tokens estimated) and encoded in the
  background for the requests that follow. Bounds: 2²² tokens and 2¹⁶ segments a lane.
- **The lanes** (`TokenizerPool`, D31): `max(1, min(4, cpus // 8))` `spawn` processes, started at
  the first pool that keys (a desktop never starts one), each dialing the routing process back on
  loopback; a request's lane is its first prompt chunk's, at most 8 jobs a lane, at most 100 ms a
  request (else approximate), a dead lane restarted after 1 s, doubling to 30 s. Each keeps its
  two latest tokenizers.

### 6.7 Model registry and artifact store

**Responsibilities.** Know what can be served (catalog plus hand entries), what is installed
where, and move bytes safely.

- **Pinned assets** stay the rule: every file is a URL, a size and a sha256; engines are pinned
  by lock files per platform. Nothing is downloaded that is not pinned, except a hand entry's own
  source.
- **Registry** (coordinator): catalog entries, families and size labels, per-mode fit (memory,
  viability), aliases, and context windows (0.8.2's `context_tokens`; 0.8.3's per-model `[context."<id>"]` window, slots and KV-cache type, with KV-aware placement).
- **Install state** becomes per node: the agent reports which weights and engine envs it holds;
  the registry aggregates "installed in the cluster" and "installed on node X".
- **Artifact distribution.** A node fetches pinned files itself, from the origin (Hugging Face,
  GitHub releases) or, in a cluster, from a **peer or a shared cache first** (the coordinator
  host, an HTTP cache, or a shared volume), always verifying sha256, so the origin is hit once per
  cluster. On Kubernetes a shared read-only volume of weights is the common pattern.
- **A fetch is a staged, restartable job.** (1) A cheap pre-check, every pinned file present at
  its pinned size (a stat, as 0.7.6 does), skips work already done. (2) Each missing file
  downloads to a temporary name, resumes after an interruption, and is renamed into place only
  after its sha256 matches; one download per file at a time, however many callers want it.
  (3) Weight files in safetensors format get a header check (open, no GPU), which catches a
  truncated or mislabelled file whose hash was pinned wrong. A stalled download is detected by
  **lack of progress** (bytes not growing for a while), not by a wall-clock timeout that a slow
  link would trip; a stall restarts the transfer a bounded number of times, and a hard failure
  waits for an operator instead of retrying forever.
- **Say how strong the guarantee is.** A catalog model is byte-identical to a pinned digest; a
  hand `[[models]]` entry downloaded by its engine is only "unchanged since it was fetched".
  `/admin/models` reports which, rather than presenting both as "verified".
- **Periodic checks never re-download.** A background check confirms files still exist at their
  size; it never re-hashes the world or calls the origin, so a network outage is never reported
  as lost weights.
- **Installs remain explicit.** A model is downloaded only when an admin asks (`fetch`), never
  because a request named it. Placement prefers nodes that already have the weights; with
  `auto_fetch` (off by default) the coordinator may fetch onto a chosen node.

*As built in 0.14:* install state is per node, and reported, not fetched: an operator prepares
engines and fetches weights on each node with the same `omnia-infer models prepare|fetch` there,
and its agent reports them in every snapshot (`installed`). A model counts as installed when this
server's home or any live node holds it, so a gateway with `--agents none` needs no weights of
its own. A hand `[[models]]` entry and an operator's own binary stay on the gateway's host (their
paths are its own). `fetch`/`prepare` on the wire, from a peer first, are 0.14.1's.

*As built in 1.1:* the rule is a file. `deploy/deps/manifest.toml` lists every pin omnia-infer
takes from outside, each with what uses it (`used_by`): the engine locks' pip roots per engine
and target (with the `--exclude-newer` time that makes `scripts/deps/lock_engines.py` reproduce each
lock byte for byte under the manifest's own `uv`), llama.cpp's archives, the shared cuBLAS
wheels, the python-build-standalone builds and every catalog variant's weights. Nothing reads
it at run time: `omnia-infer deps generate` renders `engines/builds/pins.py`, the native gateway
worker's `gateway/workers/go/pins.py`, `library/catalog/entries/weights.py` and the pins of an engine
that needs some of its own (llama.cpp's archives, the files Kokoro's worker checks) in that
engine's folder, and the engines, the Python provisioner, the gateway and the catalog read those. `deps check` (offline, a CI
job) keeps the generated modules, the locks' sha256s and the roots' specs in step with it, and
`deps impact` follows `used_by` to the engines, models, modules and tests a bump touches (and
the tests of every module importing one of those modules), so a pin-only PR runs only those
tests (D39).

*As built in 1.1: per-machine speed.* "Worth offering here" is no longer a flag a text model
carries. Each text variant carries its cost per token (`ModelCost`: the share of its weights one
token reads, its KV bytes a token, its active parameters, read from the model's `config.json` at
its pinned revision), and `SpeedEstimator` (`library/catalog/offer/speed/estimator.py`) turns it into decode and
prompt tokens a second on this host before anything is downloaded: a roofline over the device's
vendor bandwidth and FP16 figures (`library/catalog/offer/speed/hardware.py`, every row citing its page)
and a backend's prior efficiency. A text mode is viable when it fits and its estimate reaches
5 tokens a second; the listing says the estimate (`ModelModeState.speed`, additive). After a
prepare, and after a fetch while nothing was measured, `CalibrateStep` loads the smallest
installed text model of that engine through the normal pool path, times one fixed prompt
(about 512 tokens, 64 out, `ignore_eos`, streamed) and records the efficiency it reached in
`state/calibration.json`; every later estimate on that engine, mode and device uses it and says
"measured". It never runs while the device computes for anyone, is bounded to 30 s, and never
fails its job (`omnia_infer_calibrations_total{engine,mode,outcome}`); `omnia-infer models
calibrate` measures again on demand. Other kinds keep their static `ModeFit.viable`, and a
device with no row has no estimate until it is calibrated (D40).

**Evolution.** `library/catalog` stays package data. `library/install` moves to the agent.
`ModelLibrary` and `InstallRecord` become per-agent reports aggregated by the coordinator. The
`/admin/models` contract keeps its shape and gains a per-node breakdown.

### 6.8 Multimodal pipelines

omnia-infer already serves five kinds: text, speech-to-text, text-to-speech, images and
embeddings. The design treats each as a **kind** with its own engines, request shapes and
routing, and adds **pipelines** where one request uses several models.

- **Single-model kinds** route exactly like text: filters by kind and mode, load scorer. Most
  are not batched (one request per replica), so replicas scale out rather than up.
- **Vision-language models** (images in a chat request) run in engines that support them
  (vLLM, SGLang, llama.cpp with a projector). With several replicas, an **encode** stage (the
  vision encoder) may be split out (E/P/D, as llm-d explores), and its outputs cached by image
  hash so the same image is not encoded twice.
- **Pipelines** are declared, not coded per feature: a voice turn is STT → LLM → TTS; a
  card-picture request is LLM (prompt) → image model. A pipeline runs in the gateway as a
  sequence of internal requests through the same router (so each step gets placement, queues
  and metrics), streaming between steps where both sides stream (LLM tokens into TTS sentence by
  sentence).
- **Payloads.** Audio and images travel as multipart or base64 today; for large payloads the
  gateway may store them in a short-lived blob area and pass a reference to replicas on the same
  node.

**Evolution.** `engines/{stt,tts,image,embeddings}` and their `workers/*` stay. New:
a pipeline definition (data in the catalog or config) and a pipeline runner in the gateway's
services.

### 6.9 Observability and benchmarks

**Metrics** (Prometheus text at `/metrics`, token-protected or loopback-only):

- gateway: requests by model, mode, route, status; queue wait time; time to first byte; stream
  duration; waiting-room depth; `queue_full`/`model_not_ready` counts; tokens in and out when the
  engine reports usage;
- coordinator: replicas by state, loads and their duration, placements by step (a-e), drains,
  refusals by reason, agents by state, lease expiries;
- agent: device memory and utilisation, replica restarts, fetch throughput;
- engines: their own metrics, scraped by the agent and re-exported with `model`, `mode`, `node`
  labels (vLLM and SGLang already export Prometheus metrics).

*As built in 0.14:* with `[nodes]` configured, `/metrics` gains `omnia_infer_node_up{node}`,
`omnia_infer_node_report_age_seconds{node}` and `omnia_infer_node_replicas{node}`, and
`omnia_infer_agent_losses_total` counts nodes (by name, bounded by the issued node tokens) with the
reasons `unreachable` and `revoked`; without `[nodes]` `/metrics` is byte-equal to 0.13's.
`GET /admin/nodes` (admin scope, not in the client) shows each node's state, epoch, version,
platform, proxy, report age, devices, replicas and holdings; `/admin/status` keeps its shape, a
replica's `device` reading `gpu-b/nvidia:0` on a node.

*As built in 0.15:* `GET /admin/routes` (admin scope, not in the client) shows the route table
as `omnia.routing.v1` writes it. With `--agents per-gpu`, `/metrics` gains
`omnia_infer_route_table_watches_total{outcome}` (`changed`, `unchanged`),
`omnia_infer_route_table_watchers` and `omnia_infer_route_table_version`; a desktop's `/metrics`
is byte-equal to 0.14's.

*As built in 0.16:* with `[tenants]`, `/metrics` gains the tenant families
(`omnia_infer_tenant_requests_total{tenant,decision}` with `admitted`, `rate_limited`, `model`
and `displaced`; `omnia_infer_tenant_tokens_total{tenant,kind,source}`, prompt or completion,
`reported` by the engine or `estimated`; `omnia_infer_tenant_request_seconds{tenant}`,
`omnia_infer_tenant_first_chunk_seconds{tenant}` and
`omnia_infer_tenant_requests_in_flight{tenant}`), and with `--agents per-gpu` the ledger's
`omnia_infer_quota_leases_total{outcome}` (`granted`, `partial`, `refused`) and
`omnia_infer_quota_slots_held{tenant}` (`QuotaLeaseMetrics`). `tenant` is a label bounded by
what the operator made (the token store and `[tenants]`), never a client's word; tenant names
are visible to any token with `models.read`, as all of `/metrics` is. The access line gains a
`tenant` field (and `for <tenant>`) only when the request has one. `GET /admin/tenants[/{name}]`
(`cluster.admin`, not in the client) shows each tenant's terms, tokens, what it has left now and
its usage per UTC day; `PUT` and `DELETE` change a tenant's own terms live. Without `[tenants]`
`/metrics` and the access line are byte-equal to 0.15's.

*As built in 0.17:* where engines publish KV events, `/metrics` gains, each at its first use:
`omnia_infer_kv_events_total{model,kind}` (`stored`, `removed`, `cleared`, `reset`, `dropped`,
`unknown`) and `omnia_infer_kv_index_blocks{model}`; `omnia_infer_router_prefix_blocks_total
{model,mode,outcome}` (the blocks a precise pick predicts held); `omnia_infer_router_tokenize_total
{model,outcome}` (`ok`, `timeout`, `error`, `unread`) with `omnia_infer_router_tokenize_seconds
{model}`; and the cache-hit pair this section asks for, counted together for each request whose
engine reports its cached tokens: `omnia_infer_router_cached_tokens_total{model,source}`
(`predicted`, `reported`) and `omnia_infer_router_prompt_tokens_total{model}`. A desktop's
`/metrics` is byte-equal to 0.16's. `bench --conversations N --turns T --turn-chars C` sends
multi-turn chats that grow turn by turn, and its summary carries `cache_hit_rate` (the engine's
cached over prompt tokens) when the engine reports them.

*As built in 0.18:* with `[gateway] workers` above 1, the supervisor's `/metrics` is one
exposition of every process: it pulls each worker's families over its stream (`MetricsPull`,
1 s bound) and merges them with its own (`MergedExposition`: counters and histograms summed
per label set, gauges summed, one `# HELP`/`# TYPE` per family), so a dashboard reads the same
names as before, whatever N is. Six families are new, and multi-process only (a single process
renders none of them, so its `/metrics` stays byte-equal to 0.17's):
`omnia_infer_gateway_workers{state}` (`ready`, `starting`, `draining`),
`omnia_infer_gateway_worker_restarts_total{reason}` (`exited`, `fenced`),
`omnia_infer_gateway_admit_seconds` (an admit's round trip to the supervisor, less its wait in
a room: what central admission costs), `omnia_infer_gateway_worker_requests_total{process}`
(`gw-0` … : the requests each worker took; max over mean is the **imbalance**),
`omnia_infer_gateway_cpu_seconds{process}` (`supervisor`, `gw-0` …) and
`omnia_infer_gateway_scrape_misses_total` (a worker that did not answer a pull in time; its
families are left out of that scrape, not zeroed). `process` is bounded by N (at most 32).
A restarted worker's counters start again from 0 inside the sum, so across a worker's crash
`rate()` can miss that worker's increments for one scrape interval (a reset-aware merge that
keeps each worker's past is a follow-up). *1.0 built it:* a gone worker's last counters and
histograms are kept and summed in (`RetiredSums`, bounded by the label sets), and a worker that
misses a pull shows its last answer instead of nothing, so a merged counter never goes down
(only what a worker counted since its last scrape is lost when it dies). The restart reasons gain
`recycled` (a rolling recycle, D36) and `rebound` (Windows: the socket bound again after a
worker lost its listener), and with
nodes `omnia_infer_node_draining{node}` is 1 while a node drains (D37).

*As built in 0.19:* `omnia_infer_router_tokenize_total{model,outcome}` gains the tokenizer
lanes' outcomes: `local_ok`, `local_partial` (the cached prefix keyed, the rest encoded in the
background), `local_unsupported` (the engine is asked instead), `local_busy`, `local_timeout`
and `local_error` (a lane full, too slow, or restarting: the route stays approximate) and
`local_mismatch` (a shadow check differed: local tokenising is off for the model);
`omnia_infer_router_tokenize_seconds` times a lane's answer as it times an engine's. A new
family, made at first use, `omnia_infer_tokenizer_tokens_total{model,source}` (`cached`,
`encoded`), says how much of the prompts the lanes took from their PrefixStore. A desktop, a
llama.cpp pool or a pool without KV events renders none of them.

**Traces.** A request id (`X-Request-Id`, generated if absent) is the **one join key**: it
crosses gateway → agent → engine and appears in every log line and span. OpenTelemetry spans
(admission, routing decision with its scores, queue wait, load wait, upstream time to first
token, stream) are optional and off by default; the desktop pays nothing. vLLM can already export
a span per request with queue, prefill and decode times (its OTLP traces option); the agent can
point it at a tiny stdlib collector that writes JSON lines, so a single machine gets per-request
timing without running a tracing backend. For deep dives, `bench --trace` merges the gateway's
spans, the engines' spans and (optionally) a profiler capture into one timeline viewable in
Perfetto, aligning clocks on the client's and flagging any span that appears to end before it
began.

**Cache-hit signals stay separate.** The engine's aggregate hit rate, the router's *predicted*
cached tokens for a request, and the engine's *reported* cached tokens for that request are three
different numbers. Keeping predicted and actual side by side is how the prefix scorer is tuned.

**Logs.** Structured (JSON lines) with request id, model, replica, node. Today's per-worker run
logs stay; the agent ships tails to the coordinator on failure, as today's start-failure message
does.

**Benchmarks.** `omnia-infer bench` (a separate command, no server dependency) replays workloads
against any OpenAI-compatible endpoint, in the style of inference-perf and the vLLM benchmark
scripts: constant rate, Poisson arrivals, and rate sweeps; synthetic and recorded datasets
(Omnia-shaped short prompts, shared-prefix multi-turn chat, long-context, STT clips). It reports
TTFT, TPOT (time per output token), inter-token latency, end-to-end latency (p50/p90/p99),
throughput, and **goodput** (requests meeting their SLO per second). Results are JSON so CI can
compare a change against a baseline.

### 6.10 Security and multi-tenancy

Today: random 32-byte tokens stored only as sha256, named per client, revocable immediately;
scopes `use` and `admin`; a scope table that fails closed; a wrong-token lockout; a body cap;
engines bound to loopback; process titles rewritten on shared hosts; `exclusive` keeps models
off GPUs other users compute on.

Target, in order of need:

- **Finer scopes**: `infer` (per kind: `text`, `audio`, `image`), `models.read`,
  `models.manage`, `cluster.admin`; a token can be limited to a model list.
- **Quotas and rate limits per token**: requests per minute, tokens per minute and per day,
  concurrent streams; enforced in the gateway (token bucket per token, shared across gateways
  through the coordinator when there are several); answered `429` with `Retry-After`.
- **Priorities and fairness**: a token carries a priority class used by flow control (6.2) and
  preemption (6.3); fair queuing across tokens so one client cannot starve another.
- **Tenants**: a tenant groups tokens, quotas and a model allow-list; usage is accounted per
  tenant (tokens in/out, audio seconds, images) for reporting, not billing.
- **Node identity** (as built in 0.14, D18): an agent joins with a node token issued by the
  coordinator (`token issue|rotate|revoke --node`, a store of its own, rotation with a grace
  period) and talks over TLS checked against the operator's CA; a node token can only register
  and report, never call `/v1` or `/admin`. The gateway reaches a node's proxy over TLS with a
  data token new at every epoch; engines still bind 127.0.0.1. Mutual TLS remains an option, not
  built: a bearer over verified TLS suffices, and mTLS would add a certificate per node.
- **Data handling**: prompts and audio are never logged by default; request logging is opt-in
  per tenant. KV tiers on disk or remote hold derived prompt data and are scoped per tenant when
  shared (a prefix from one tenant is never served to another unless the operator allows it).

*As built in 0.16 (D22-D24):*

- **Scopes.** One table maps every route to one permission:

  | Route | Permission |
  |---|---|
  | `POST /v1/chat/completions`, `/v1/completions`, any other `POST /v1/*` | `infer.text` |
  | `POST /v1/embeddings` | `infer.embeddings` |
  | `POST /v1/audio/*` | `infer.audio` |
  | `POST /v1/images/*` | `infer.image` |
  | `GET /v1/*`, `GET /admin/*`, `GET /metrics` | `models.read` |
  | `PUT /admin/settings`, `POST /admin/warm`, `POST /admin/stop` | `models.operate` |
  | prepare, fetch, `DELETE` a model, `DELETE` a job | `models.manage` |
  | `/admin/nodes`, `/admin/routes`, `/admin/tenants*`, anything the table does not name | `cluster.admin` |

  A token's scopes are names: `use` grants exactly what it granted in 0.15 (`infer.*`,
  `models.read`, `models.operate`), `admin` everything, a permission's own name itself, and an
  unknown name nothing (`token issue|adopt|set --scope P`). A `use` or `admin` token is refused
  with 0.15's words; a narrower one is told which scope it lacks. A model allow-list is a
  tenant's, not a token's (`models`, below).
- **Tenants.** A tenant is a group of tokens: a token's `tenant` field (`--tenant T`), else its
  own name, so every token is its own tenant by default. `[tenants]` holds every tenant's
  defaults and `[tenants."<name>"]` one tenant's own keys, laid over them key by key: `weight`
  (its share of a full room), `priority` (`high`, `normal`, `low`), `requests_per_minute`,
  `tokens_per_minute`, `tokens_per_day` (a UTC day), `concurrent` (requests in flight) and
  `models` (globs over model ids; a model outside them is `403 forbidden`). The table being there
  at `serve`'s start turns tenancy on; hand edits are read at start only, while `PUT` and
  `DELETE /admin/tenants/{name}` rewrite the `[tenants]` tables (comments in them are not kept)
  and apply at once.
- **Quotas are leases (D24).** The coordinator's `QuotaLedger` holds, per tenant, a token bucket
  for requests a minute and one for tokens a minute, an allowance a UTC day and the concurrency
  slots each gateway holds. A gateway's `QuotaGate` admits a request only against allowances it
  holds, leased from the ledger (`omnia.quota.v1` `Lease`): in process every lease is exact and
  immediate; a gateway elsewhere leases in chunks (a twentieth of a minute's allowance), reports
  what it spent and gives back what it holds idle every second, and what it holds lapses after
  the lease's ttl (10 s). So N gateways never admit more than the limits allow; an allowance not
  used only under-admits. Over a limit is `429 rate_limited` with the `limit` that bound and
  `Retry-After`.
- **Tokens are charged after the reply** (a debt model): a request is admitted while its tenant
  holds at least one token of allowance, and what it used beyond that is charged as debt, so a
  tenant can overshoot by at most what its requests in flight use, and is refused until its
  bucket refills. In process each request prepays its own token (none carried over from another
  request), so a limit lowered live applies to the very next request; a remote gateway's chunk
  is spent or lapses within the lease's ttl. A day's allowance is only ever refunded what it
  funded itself. Usage is the engine's own (`usage` in a JSON reply, in a stream's last events)
  or, when it reports none, estimated (a quarter of the request's bytes as prompt tokens, a
  stream's events as completion tokens) and counted apart. Audio and image requests count as
  requests only.
- **Usage books.** `state/usage.json` holds each tenant's requests, refunds, tokens (reported
  and estimated) and refusals per UTC day, the last 31 days, written every minute and at
  shutdown, read back at start (today's daily allowance survives a restart).

### 6.11 Deployment shapes

| Shape | Processes | Discovery | Install |
|---|---|---|---|
| **Single desktop** (Omnia runs it) | one: gateway + coordinator + in-process agent | none | Omnia installs and starts it; zero config |
| **Single server** | one process (default) or `--agents per-gpu` | localhost | `scripts/` + systemd unit (today), optional tunnel; `omnia-infer[kv]` (0.19) where vLLM serves a model on more than one copy, so the routing process tokenises prompts itself |
| **Single server with gateway workers** (0.18) | a supervisor (coordinator + central admission) and `[gateway] workers` = N `omnia-infer gateway` processes on one shared socket; with or without `--agents per-gpu` | the supervisor starts its workers; each dials it back on loopback with the run's secret | the same package; one setting (`serve --workers N` for a run). For many short concurrent requests, where one process's CPU is the limit; a desktop keeps 1. Since 1.0 the workers are replaced one at a time with no failed request (`POST /admin/gateway/recycle`). Since 1.1 `[gateway] worker = "go"` runs the native worker instead, fetched for the platform and version (D44) |
| **Small cluster** (a few hosts; 0.14) | coordinator + gateway on one host (`[nodes]`, `--agents per-gpu` or `none`); `omnia-infer agent --coordinator https://... --data-listen ...` on others, under a service manager | agents dial in over TLS with a node token; the gateway reaches each node's proxy (LAN or VPN) | same package and `major.minor` on every host (patches may differ), one OS and accelerator family; models prepared on each node. Since 1.0 a node's service stop drains it (`--drain-seconds`), so nodes upgrade one at a time with no failed request |
| **Kubernetes** | gateway/coordinator Deployment; agents as a DaemonSet (one per GPU node) or engine pods managed by Kubernetes directly | Kubernetes API | a Helm chart |

**On Kubernetes, two integration levels:**

1. **omnia-infer as its own gateway.** The Helm chart runs the gateway/coordinator and an agent
   DaemonSet; Kubernetes provides nodes and restarts, omnia-infer keeps its own placement
   (including multi-model packing on one GPU, which per-pod GPU requests do not express well).
   Weights come from a shared volume.
2. **Gateway API Inference Extension.** Each model's replicas are pods in an `InferencePool`;
   an Envoy-based gateway asks an **endpoint picker** which pod takes each request. omnia-infer
   can then provide its router (the filter/scorer/picker pipeline of 6.2) as an endpoint picker
   implementation, or use an existing one (llm-d's scheduler) and keep only the registry,
   catalog and admin API. This level suits operators who already run a Gateway API
   implementation and want one model per pod.

The desktop path never pulls in Kubernetes, Envoy or a database: everything above it is optional
packages or separate commands.

### 6.12 The kernel layer

Custom CUDA, ROCm and CPU kernels are where a serving system's last factor of performance lives.
omnia-infer does not own a model executor, so kernels plug in **where engines already accept
them**:

| Plug point | Engine | What plugs in |
|---|---|---|
| Custom ops | vLLM (PyTorch custom ops registered with `torch.library`, out-of-tree platform and general plugins discovered through Python entry points) | fused activations, norms, quantised GEMMs, MoE routing |
| Attention backend | vLLM (selectable backends: FlashAttention, FlashInfer, Triton, ...), SGLang | a paged-attention or MLA kernel tuned for a device |
| Kernel library | SGLang (`sgl-kernel`) | same, for SGLang |
| ggml backends | llama.cpp (CUDA, ROCm/HIP, Metal, Vulkan, CPU SIMD) | quantised matmul and attention for GGUF models; CPU paths for the desktop |
| Metal | MLX | Apple Silicon kernels |
| Whisper / ONNX | faster-whisper (CTranslate2), mlx-whisper (MLX, Metal; 0.20), ONNX Runtime execution providers | speech and embedding kernels |

**A kernel pack** is a pinned, versioned artifact (a wheel or shared library with a sha256, like
any engine asset) that an engine env installs and an engine loads as a plugin. Prefer the
engine's extension points in this order: its registration APIs and entry-point plugins (vLLM's
platform and general plugins, custom-op registration, the attention-backend registry); then a
patch applied once at plugin load; source patches to the engine only as a last resort, each with
a recorded baseline so an engine upgrade shows exactly what to re-check. Compiled kernels are
registered as PyTorch custom ops with a schema and a "fake" (meta) implementation, so
`torch.compile` and CUDA graph capture can see them; each one is warmed up at start-up, before
graph capture, never lazily in the first request.

The **kernel registry** is data, not a central list: each **op** declares its schema and its
reference implementation; each **implementation** of it declares its backend (CUDA, ROCm, CPU,
Metal), architectures, dtypes, shape constraints, priority and whether it is experimental.
Selection picks the highest-priority implementation whose constraints hold for this device,
dtype and shape, falls back to the reference when none does, caches the choice per shape, and
**logs why each other implementation was rejected**, so "why is this slow?" has an answer. The
order of authority is: the model profile's explicit choice, then an environment variable meant
only for A/B experiments, then the declarations; an unknown op or implementation name is an
error at start-up, before any engine process spawns. A model profile opts in
(`kernels = {"fused_moe" = "v2"}`); the agent installs the pack into the engine env during
`prepare`.

**Benchmarking a kernel**, three levels, each required before a kernel is turned on by default.
One **spec** per op drives the first two: its test cases, input generators, per-dtype
tolerances, and the FLOPs and bytes each case moves.

1. **Correctness**: every implementation × dtype × case against the reference op, with
   tolerances per dtype, plus properties that matter for serving (works under graph capture,
   accepts strided inputs, deterministic where it claims to be). The reference side runs on CPU,
   so CI without a GPU still checks the harness.
2. **Microbenchmark**: the op alone over a grid of shapes taken from real models (batch, sequence
   length, head count, hidden size), on each target device, timed interleaved with the baseline
   and under graph capture, reporting time and achieved bandwidth or FLOPs against the device
   peak. A candidate passes only if it is not slower than the baseline on any shape beyond a
   **noise-aware margin** (derived from the baseline's own run-to-run variance), and a shape it
   cannot run counts as a failure, not a skip. Results are JSON, rendered into the PR.
3. **End to end**: `omnia-infer bench` against two replicas of the same model, with and without
   the kernel, routed by the gateway (an A/B profile), comparing TTFT, TPOT and goodput.

**Evolution.** New: a `kernels` option on engines that accept plugins, a kernel-pack asset type
in the catalog, and a `bench kernels` harness. Nothing changes for engines that do not accept
plugins.

**Where it lies since 1.8 (D54).** One package, `extensions/omnia_ext/`: `kernels/` is the op library
(`ops/<op>/` with one folder per chip, and in `blocks/` the pieces of kernel code that several ops put
together), `mlx/` what plugs it into mlx-lm's server (`bindings/`, `models/`, `patches/`), `base.py`,
`registry.py` and `guard.py` the frame both stand on; `tests/` and `bench/` beside it have the same tree.
It is no wheel any more: it reaches an engine with omnia-infer's own code, in the copy every engine's
environment is pointed at. An `Extension` is an `Optimisation` now, a `KernelImpl` a `Kernel`,
`SplitkSizing` `RowGrid`, `splitk.h` `threading/parallel_rows.h`. CONTRIBUTING.md ("Kernels and
extensions") describes it as it is; the two paragraphs below tell how it was built and measured.

**As built in 1.1 (D41).** The op library is `extensions/kernels/` (the wheel
`omnia-kernels`; `src/omnia_kernels/`, its tests in `tests/` mirroring it, its
microbenchmarks in `bench/`): `core/registry.py` reads every `ops/<op>/op.toml` strictly,
`core/dispatch.py` selects per device, dtype and shape (the model's own choice, then the
declarations: no environment variable), caches the choice, logs every rejection, and rejects
an implementation that fails to build or warm up (the stock path runs). Each op folder holds
`op.toml`, `spec.py`, `reference.py` (numpy), `impls/base.py` (the op's abstract base, a
`KernelImpl`) and one `impls/<backend>/` subclass each. The first op, `qmv4`, is the 4-bit
(group 64) decode GEMV of Qwen3 4B, on Metal through MLX's own `mx.fast.metal_kernel` (k split
across simdgroups; its constants written into one kernel per shape, since each template
argument costs about 0.6 µs of CPU a call), and on the CPU as the reference. Engines take it
through **extensions**, one package per engine installed into its venv by its `[[wheel]]
origin = "ours"` row, laid out by role (`runtime/`, `system/`, `patch/`, `ops/<op>/`,
`models/<family>/`): `extensions/mlx` launches `python -m omnia_ext_mlx`, which answers to the
model's id (`mlx_lm.server` alone loads whatever a request names) and wraps mlx-lm's loader
once (version-guarded by the row's `tested_with`) to swap 4-bit quantised linears for ones whose
single-row call runs the kernel; `extensions/vllm` is a skeleton on vLLM's `general_plugins`
entry point and `CustomOp.register_oot`, registering nothing until an op has a CUDA
implementation. Each optimisation is an `Extension` with an id (`qmv4`, the op's own binding;
`qwen3.qmv4_mlp`, Qwen3's MLP only) that registers itself into its engine's
`ExtensionRegistry`; a catalog variant lists the ops it may run in `extensions` and names its
optimisations and their options in `additional_config` (`{"qwen3.qmv4_mlp": {"impl":
"metal_v1"}}`); the argv shows both (D14). Measured on an M4
16 GB Mac, with other work running beside it (hence the ranges over repeated runs):

| Level | Result | Bar | Verdict |
|---|---|---|---|
| Correctness | every implementation x dtype (bf16, fp16) x the six decode shapes within rtol 2e-2, atol 1e-2 of the numpy reference; closer to a float64 reference than MLX's own kernel (it accumulates in float32) | all cases | met |
| Microbenchmark (`bench_qmv4.py`, 20 interleaved runs, weights beyond the cache) | on the quietest run, q 1.05x, k/v 1.01x, o 1.07x, gate/up 1.06x, down 1.05x and lm_head 1.05x of `mx.quantized_matmul`, at 101-105 GB/s (84-88% of 120 GB/s; k/v 85 GB/s); three runs under heavy load from other work spread 0.81-1.07x, no shape beyond its noise margin | not slower beyond 2 sigma of the baseline on any shape; 1.10x on the three largest as a stretch | met on every shape in every run; stretch not met (1.05-1.06x) |
| End to end (`omnia-infer bench`, 1 stream, 256 tokens, 20 requests, 3 interleaved runs, the reference forced as the stock side) | through the gateway under heavy load from other work, 26.6 tok/s against 29.3 (0.91x); straight to the engine under lighter load, 25.0 against 25.9 (0.96x); `qwen3.qmv4_mlp` (the MLP only, 108 calls a step), 31.2 against 34.6 (0.90x). The GPU's time per decode step falls 5-7%, but each of the step's 252 custom-kernel calls costs about 2.7 µs of CPU against 0.45 µs for MLX's own op, and `mlx_lm.server` does not hide it | 1.03x, no slower shape | not met: off |
| Output agreement (32 prompts, 128 greedy tokens) | 99.3% of next tokens agree (teacher-forced); 11 of 32 continuations identical to the end; largest logit difference 2.7 (bf16 rounding over 36 layers) | 99% | met |

So qmv4 alone shipped installed but off.

**Fused decode (after 1.1.1).** Measured on a quiet M4, the CPU was not what held qmv4 back: a decode
step of Qwen3 4B spends about 11 ms of CPU (building and encoding its graph) against about 25 ms
of GPU, and mlx-lm overlaps the two, so each custom call's extra CPU is hidden (the "0.90-0.96x"
runs above shared the machine with other work). The GPU's step is bound by the mat-vecs'
bandwidth: MLX's `qmv_fast` reads 85-90 GB/s in a dependent chain of the model's own layers (its
microbenchmark's 100 independent calls overlap and hide each kernel's ramp and tail). Four fused
ops act on that, each with a spec, a numpy reference, a CPU implementation and two Metal ones:
`qkv4` (the input RMSNorm, then q, k and v in one launch), `qkrope` (the per-head q and k norms
and RoPE in one), `qmvadd4` (o_proj and the residual add) and `qmlp4` (the post-attention norm,
gate, up and SiLU x mul in one launch, then down and the residual). `metal_exact` reproduces
MLX's own summation order (`include/metal/mlx_exact.h`: `qmv_fast`, `rms_single_row`,
`rope_single`, `Sigmoid`), so it is bit-identical to the stock ops; launch count alone gained
nothing measurable (0.99-1.02x end to end). `metal_v1`, the default, reads every row split
across a threadgroup (`include/metal/splitk.h`, sized per shape by `SplitkSizing`): 4-10% more
bandwidth in chains of the real blocks, and results equal to the stock ops' to bf16 rounding.
The mlx extension's `qwen3.fused_decode` swaps every Qwen3 decoder layer for a
`FusedDecoderBlock` (the same parameters) whose single-row step runs them: 10 launches a layer
instead of 20; a prompt, a batch of more than one and anything the dispatcher refuses run
mlx-lm's own code, and `{"qwen3.fused_decode": {"exact": true}}` picks the exact kernels. The
lm_head stays stock: at 151,936 rows MLX's kernel reads faster than any split-k sizing. A C++
primitive was not needed (the fused step's CPU encode falls from about 12 ms to 7 ms). Measured
on an M4 16 GB Mac, Qwen3-4B-Instruct-2507 4-bit, only on a quiet machine:

| Level | Result | Bar | Verdict |
|---|---|---|---|
| Correctness | every implementation x dtype (bf16, fp16) x Qwen3 4B's cases within its spec's tolerance of the numpy reference; `metal_exact` bit-identical to the stock ops (bf16, fp16, fp32; group sizes 32, 64, 128), on the real checkpoint too (teacher-forced logits equal, every continuation identical), and through mlx-lm's batch cache (`mlx_lm.server` runs even one stream through its batch generator) | all cases | met |
| Microbenchmark (`bench_fused.py`: a 36-deep dependent chain, 20 interleaved runs, the default implementations against the stock ops they replace) | qkv4 1.15x, qkrope 1.32x, qmvadd4 1.09x, qmlp4 1.06x, each beyond its noise margin | not slower beyond 2 sigma | met |
| End to end in one process (`bench_qwen3_decode.py`: 5 clean rounds x 4 prompts of 512 tokens, 256 greedy tokens, stock and fused alternating prompt by prompt) | decode 40.4 against 43.0 tok/s, 1.063x (each prompt 1.04-1.09x, median 1.061x); TTFT 1712 against 1708 ms | 1.05x decode, prefill not slower | met |
| End to end through `mlx_lm.server` (`omnia-infer bench` straight to the engine: 1 stream, 256 tokens, 4 requests a side per round, 5 clean rounds, one server at a time, alternating) | TPOT 24.8 against 23.7 ms (40.3 against 42.3 tok/s: 1.049x of the medians; each round 1.049-1.067x, median 1.055x); TTFT 141 against 133 ms; at 4 streams (batched: the stock path on both sides) 1.00-1.01x | 1.05x decode, prefill not slower | met |
| Output agreement (the default kernels) | 99.9% of next tokens agree teacher-forced; 30 of 40 continuations identical to 256 tokens; the largest logit difference, 30, at one step of a repetitive 512-token prompt whose logits peak near 43 (any order other than MLX's moves it as much: qmv4 alone shows 15 there) | explained and bounded | met; `exact = true` for bit-identity |

A round was kept when it started with the GPU idle and no other process used more than 1.2
cores during it; rounds under heavier load from other work spread 0.94-1.08x. So
`qwen3.fused_decode` is on for Qwen3 4B's MLX variant (still the last of its engines on a Mac):
its catalog row lists the four ops in `extensions` and names `{"qwen3.fused_decode": {}}`.

### 6.13 Concurrency and language policy

Across the serving systems surveyed in section 8, native code (Rust, Go, C++) appears in four
places only: the front door and the router inside it, bulk data movers, Kubernetes controllers,
and the batch loop of an engine not written in Python. Control loops, planners, launchers and
engine schedulers stay in Python, and every project that went native first spread its Python
front over processes and only then rewrote that same tier, through that same process seam. This
section is omnia-infer's version of that rule; the evidence is in the research's §B.

**The rules**

1. **One asyncio loop per process on the hot path, and no threads there.** Every step of a
   request (parse, auth, route, admit, relay) is bounded, synchronous CPU work between awaits.
   The 0.12 router already is: `route()` never awaits, the body parse is capped at 1 MiB and its
   hashing takes microseconds.
2. **Threads only for blocking native or OS calls, off the hot path:** device probes,
   `nvidia-smi`, file I/O, the sha256 of a weight file (`asyncio.to_thread`; `hashlib` releases
   the GIL on large buffers). A thread never runs CPU-bound Python bytecode.
3. **CPU-bound Python work goes to processes.** Today that is image and audio decoding (already
   inside worker processes) and installs. If prompt rendering or tokenisation for precise prefix
   routing ever costs enough to show in `bench`, it moves to a `ProcessPoolExecutor` started with
   `spawn` (safe on Windows); until then the engine renders (D15). *As built in 0.19 (D31):* it
   did show (0.17's 21 ms engine call), and the routing process's tokenizer lanes are `spawn`
   processes of their own that dial it back on loopback (a `ProcessPoolExecutor`'s queue and
   management thread cost more per call than the socket's two writes); `router/prompts/lanes/pool.py` is C1's
   one allow-listed module.
4. **Free-threaded Python is watched, not relied on.** It is supported from Python 3.14 (PEP
   779), but the engines' wheels, uvicorn and httpx would all have to be free-thread clean first.
   Revisited at 1.x.
5. **More cores means more gateway processes, not threads** (0.18, built ahead of the trigger
   below): one supervisor process, the coordinator with the rooms, the router and the KV index,
   and N gateway workers (`[gateway] workers`, `serve --workers`) that hold the whole CPU-bound
   request path (HTTP, auth, parsing, tokenising, the send and the relay). The supervisor binds
   the socket and shares it with each worker, as uvicorn's own multi-process supervisor does on
   every OS, so nothing needs `SO_REUSEPORT`, which Windows lacks (D28). Workers long-poll the
   route table (the Ray Serve pattern) and lease quotas from the supervisor's ledger; *as
   built*, the load counts are not merged but kept once: a worker asks the supervisor for every
   admission over `omnia.gateway.v1` (D29, D30), so N workers decide exactly as one process
   would, at the cost of a loopback round trip and the supervisor's CPU per request (measured
   below). `serve` with no flags keeps N = 1 with the coordinator in the same process, byte for
   byte 0.17: the desktop shape never changes.

**What may be rewritten natively, and what triggers it.** Every trigger is measured by
`bench --overhead` against `omnia-infer fake-engine` (no model time, a set token rate), so only
what the gateway adds is counted; `bench` also gains `omnia_infer_process_cpu_seconds_total`.

| Component | Native candidate | Trigger | Then |
|---|---|---|---|
| **Gateway data plane** (auth check, admission, router, relay) | Rust (axum/hyper) or Go, behind `routing.v1` | with 0.18's workers at N ≤ 4, the target load is not met, or the gateway adds more than 10 ms or 5% of the model's p99 TTFT, whichever is larger | a 1.x spike that must pass the gateway suite and beat N Python workers on `bench --overhead`; the desktop never needs it. *1.1:* done as a Go gateway worker behind `gateway.v1` (D44, measured below) |
| **Tokenizer for prefix hashing** (0.17) | only as part of a native gateway | tokenisation above 1 ms p99 per request, or above 20% of gateway CPU | first the engine's render endpoint or HF `tokenizers` (already Rust) in-process, then a process pool |
| **KV block index** (0.17; **built in 1.1, Rust**, D43) | a Go or Rust indexer, as llm-d's | KV event ingest above about 50 000 blocks/s, or index memory over budget | the same `kv.v1` events in front of it; built ahead of its trigger by the maintainer's decision, as 0.18's workers were, the Python index kept as the oracle and the fallback |

**The recorded baseline (0.15).** `bench --overhead` is `bench --baseline-url`: the same plan
straight to an engine, then through the gateway, with an `overhead` line (TTFT p50 and p99 and
E2E p99 added; the share of p99 TTFT; whether the trigger above is met). The rig,
`tests/fakes/overhead.py`, serves the `/v1` surface (chat router, pipeline, telemetry
middleware) over a pool of two `fake-engine` replicas with the default routing profile, so every
request is routed, and measures the gateway's own CPU per 1000 requests (`time.process_time()`;
bench runs in another process). 3000 requests at concurrency 8 and 16 tokens each, the median
of three interleaved runs per version, on an otherwise idle laptop (Apple silicon,
Python 3.13):

| Version | TTFT added, p50 | TTFT added, p99 | Gateway CPU per 1000 requests |
|---|---|---|---|
| 0.14.0 | 4.82 ms | 5.84 ms | 0.832 s |
| 0.15.0 | 4.83 ms | 5.19 ms | 0.834 s |

0.15 adds 0.01 ms at p50 over 0.14 (the bound was 0.2 ms): building the route-table row per
request costs nothing measurable. Neither is near the trigger (10 ms at these TTFTs). On a
shared Linux server under a load average above 70 on 48 cores, the same rig measured 80 to
130 ms added at p50 for both versions alike: what a busy host's scheduler adds, not the
gateway; the numbers that count are taken on a quiet host.

**0.16 (tenancy).** The same rig with `--tenants 2` spreads the requests over two tenants,
through the in-process quota gate and fair waiting rooms; the median of three interleaved runs
per row, in one session on the same laptop:

| Version | TTFT added, p50 | TTFT added, p99 | Gateway CPU per 1000 requests |
|---|---|---|---|
| 0.15.0 (the same session) | 5.31 ms | 11.21 ms | 0.933 s |
| 0.16.0, no `[tenants]` | 5.32 ms | 6.30 ms | 0.906 s |
| 0.16.0, `[tenants]`, 2 tenants | 5.71 ms | 8.74 ms | 0.967 s |

Without `[tenants]` 0.16 adds 0.01 ms at p50 over 0.15 (the bound was 0.2 ms). With it, 0.39 ms
at p50 over the same build without (0.33 ms, the median of a second set of five interleaved
pairs): over the 0.3 ms bound set for it by less than the runs' own spread (±0.3 ms), and about
50 µs of gateway CPU a request (the gate's in-process ledger calls, the fair room, the usage tap
on every chunk, the tenant metrics). Far from the trigger. On the shared server, under a load
average of 24 on 48 cores, every row measured 46 to 48 ms at p50: the host again.

**0.17 (cache-aware routing).** The same rig, 2000 requests at concurrency 8 with a
4000-character prompt, the median of three interleaved runs per row, on the same laptop:

| Version | TTFT added, p50 | TTFT added, p99 | Gateway CPU per 1000 requests |
|---|---|---|---|
| 0.16.0 | 5.69 ms | 6.72 ms | 0.946 s |
| 0.17.0, no KV events | 5.66 ms | 6.37 ms | 0.952 s |
| 0.17.0, KV events (`--kv`) | 14.20 ms | 24.60 ms | 1.932 s |

Without KV events 0.17 adds nothing over 0.16 (the bound was 0.2 ms). With them every routed
request first asks an engine for its tokens: on fake engines that call takes 5.7 ms at p50 and
14.5 ms at p99, and doubles the gateway's CPU per request; on the real server (vLLM 0.16,
Qwen2.5-14B-Instruct-AWQ on two RTX A5000, 32 clients) 21 ms on average, 82% under 25 ms,
99.7% under 50 ms, 3 of about 3000 over the 100 ms bound. **The tokenisation trigger above
(1 ms p99, or 20% of the gateway's CPU) is met.** The named next step is a tokenizer in the
gateway's own processes (HF `tokenizers` in a `spawn` process pool, with the model's template),
which also takes the call off the engine. The KV index's trigger is far off: the agent's keying
and the index's ingest run at about 735,000 blocks a second (50,000 is the trigger), and the
index holds at most `max_replicas × 147,456` entries a pool.

**0.17 live (cache-aware routing, two replicas, the median of three interleaved A/B runs).**
Prefix-cache hit rate is the engines' own `vllm:prefix_cache_hits_total /
vllm:prefix_cache_queries_total` over each run.

| Workload | 0.16.0 | 0.17.0, precise | Bar | |
|---|---|---|---|---|
| W1b, 64 groups × 6000 characters, 32 clients | hit 0.80, TTFT p50 1574 ms, p99 5.66 s, 610 tok/s | hit 0.80, 1584 ms, 5.66 s, 608 tok/s | hit +0.05, TTFT p50 ≤ 0.85× | invalid: about 98% of each prompt was already cached (no pressure) |
| W1b′, 160 groups × 10000 characters (about 3× the two replicas' 126,560 KV tokens), 32 clients, 1024 requests | hit 0.467, TTFT p50 4167 ms, p99 7.56 s, 280 tok/s | hit 0.509 (+0.042), 4079 ms (0.98×), 7.58 s (1.00×), 293 tok/s (1.05×) | hit +0.05, TTFT p50 ≤ 0.85×, p99 ≤ 1.05×, tok/s ≥ 1.0× | missed: hit and TTFT p50 |
| W0, no shared prefix, 16 clients | 977 tok/s, TTFT p50 66.7 ms, p99 280 ms | 969 tok/s (−0.8%), 69.5 ms (+2.8 ms), 300 ms | tok/s ± 2%, TTFT p50 + 3 ms | met |

Calibration held: the router's predicted cached tokens were within 0.3–0.8% of the engines'
reported ones (bar 10%), and in the capture run every key predicted from `/tokenize` was among
the keys the engine stored. The `kv_room` ablation on W1b (0.5 against 0) found no gain (hit 0.80
against 0.81, TTFT p50 1.58 s both), so its default weight is 0. A retry of W1b with
speculation held 20 s did not change the outcome either. Under pressure precise routing raises
the hit rate by about four points and throughput by about five percent, but the engine's
`/tokenize` round trip (about 21 ms, before every routed request) eats most of the prefill it
saves; precise routing therefore ships opt-in (`[engines.vllm] kv_events = true`) until the
in-gateway tokenizer above removes that call. Zero errors and zero `queue_full` in every run.

**0.18 (gateway workers): the CPU ceiling.** The rig `tests/fakes/ceiling.py` runs the real
`ServerRunner` over eight `fake-engine` replicas of one model (one token a reply, sequence limit
64, so only the gateway is measured), single or with N workers; four `bench` processes give the
load. On the shared Linux server (two 12-core Xeons at 2.1 GHz, 18 of their 48 threads pinned
busy by another job, load average 19 to 23, the deployment's Python 3.10): the gateway's
processes pinned to N+1 whole free cores, the engines and the clients on the busy cores' idle
hyperthreads; the median of three interleaved runs per row:

| Workers | Peak req/s (clients) | req/s at 128 clients | 16-token streams, req/s at 128 | Gateway CPU per 1000 requests, workers summed | Supervisor CPU per request | Imbalance | Admit p50 / p99 (32 clients) |
|---|---|---|---|---|---|---|---|
| 1 | 216 (4) | 163 | 134 | 4.8–6.3 s | — | — | — |
| 2 | 364 (4) | 315 | 272 | 5.2–6.8 s | 0.78–1.18 ms | 1.00–1.12 | 9.5 / 24.8 ms |
| 4 | 656 (32) | 615 | 478 | 5.3–6.3 s | 0.65–0.79 ms | 1.01–1.16 | 6.4 / 41.4 ms |

Against the bars: **N = 4 serves 3.0× the single process's peak** (3.8× at 128 clients, 3.6× on
streams; bar 3.0×, met), and the **imbalance** stays at or under 1.16 (bar 1.25, met). The
**supervisor's CPU, 0.65 to 0.79 ms a request at N = 4, misses its bar of 150 µs**: on a quiet
laptop (Apple silicon, Python 3.14), where the single process spends 1.38 ms a request, it is
about 190 µs; on either host it is about an eighth of a request's whole cost (frame decoding,
the pool's admission and the router, the event loop's wake-ups, none dominant), so this host's
supervisor would saturate near 1,400 requests a second, about eight workers. **What the admit
round trip adds**, on paced streams (16 tokens at 200 a second, 8 clients, no process
saturated): TTFT p50 11.17 ms single, 12.31 ms at N = 2 (+1.1 ms; bar +0.5 ms, missed), p99
23.6 ms against 18.1 ms (lower: the work is spread). No configuration kept the added p99 TTFT
under 10 ms on this host at any load step: at 4 clients a single process already adds 18 ms at
p99 (it spends about 5 ms of CPU a request here), N = 4 14 ms. The two misses meet Q14's trigger
(a credit fast path, or binary frames); neither is a correctness issue, and 0.18 ships as
designed. Workers are worth it where one process's core is the limit; with few clients, one
process answers sooner.

**0.18 at N = 1 (the regression bound).** `tests/fakes/overhead.py`, 2000 requests at
concurrency 8 and 16 tokens, the median of three interleaved runs:

| Host | Version | TTFT added, p50 | TTFT added, p99 | Gateway CPU per 1000 requests |
|---|---|---|---|---|
| laptop (Apple silicon, Python 3.14) | 0.17.0 | 5.25 ms | 6.67 ms | 0.912 s |
| | 0.18.0 | 5.23 ms | 6.71 ms | 0.908 s |
| server (as above, saturated by the rig) | 0.17.0 | 42.25 ms | 57.40 ms | 5.448 s |
| | 0.18.0 | 42.18 ms | 57.77 ms | 5.507 s |

0.18 adds nothing at N = 1 (−0.02 and −0.07 ms at p50; bound 0.2 ms) and its CPU is within
−0.4% and +1.1% (bound ±3%).

**0.18 live (two RTX A5000, Qwen2.5-14B-Instruct-AWQ on vLLM, two replicas, KV events on; the
median of three interleaved runs per row; load average 30 to 33).** W0: no shared prefix, 16
clients, 384 requests of 64 tokens; W3: 64 clients, 1024 requests of 32 tokens; W1b′: 0.17's
pressure run (128 groups × 10,000 characters, 32 clients, 1024 requests of 64 tokens).

| Workload | 0.17.0 | 0.18.0, `workers = 1` | 0.18.0, `workers = 4` |
|---|---|---|---|
| W0 | 976 tok/s, TTFT p50 64.4 ms, p99 162 ms, hit 0.923 | 979 tok/s (+0.3%), 64.9 ms (+0.6 ms), 157 ms, 0.923 | 988 tok/s (+1.3%), 61.8 ms (−2.6 ms), 80 ms, 0.923 |
| W3 | 1841 tok/s, 346 ms, 552 ms, 8 `queue_full` a run | 1874 tok/s (+1.8%), 323 ms, 709 ms, 0 errors | 2452 tok/s (+33%), 102 ms (0.30×), 280 ms, 0 errors |
| W1b′ | 279 tok/s, 2370 ms, 6.99 s, hit 0.977 | 279 tok/s (−0.3%), 2412 ms (+42 ms), 7.00 s, 0.981 | 290 tok/s (+3.8%), 2320 ms (−50 ms), 6.78 s, 0.976 |

`workers = 1` against 0.17: throughput within ±2% (met), hit rate within 0.01 (met), TTFT p50
within +3 ms on W0 (met); on W1b′ +42 ms (1.8%), within the runs' own spread (0.17.0 alone
ran 2218 to 2755 ms), so the 3 ms bar is below what this workload can resolve. `workers = 4`
against 0.17: throughput ≥ 0.98× and TTFT p50 not above it on every workload (met), hit rate
within 0.02 (met). W3's 64 clients starting at once were refused 7 or 8 times a run by 0.17.0
on the server's Python 3.10: a burst counted itself as waiting before taking its free slot and
filled the 16-deep room (fixed in 0.18.0, so the "0 errors" bar holds for 0.18 only). With 64
clients, four workers cut W3's TTFT p50 from 323 ms to 102 ms: the single gateway process was
the bottleneck on this busy host, which is exactly the case workers are for.

**0.18 chaos, live** (W3's 64 clients for 90 s on `workers = 4`, the same two GPUs): one worker
killed with `SIGKILL` at 40 s. 3 requests failed (`connection_error`: those its clients had in
flight on it), 7018 completed; the supervisor had it ready again 2.3 s later; the next 256
requests all succeeded, and the pool's in-flight count was back to 0.

**0.19 (the routing process's tokenizer).** On the laptop's overhead rig (the same rig, 2000
requests at concurrency 8, a 4000-character prompt, fake engines tokenising with the real
Qwen2.5 tokenizer; the median of three interleaved runs): no KV events add 5.56 ms at p50 and
6.24 ms at p99 (0.18.0: 5.64 and 6.95; CPU 0.940 s against 0.959 s per 1000 requests: N = 1
unchanged, bar ±0.2 ms and ±3%, met); 0.18's precise routing through the engine's `/tokenize`
adds 13.84 and 24.02 ms (1.93 s of CPU); 0.19's local tokenising adds 7.4 and 9.6 ms (1.08 s of
CPU), a lane's answer taking 1.6 to 1.7 ms at p50 and 2.3 ms at p99 on the loop (a lane alone,
on an idle loop: 0.19 ms at p50, 0.79 ms at p99). Against no KV events that is +1.9 ms at p50
and +3.3 ms at p99: over its bars (0.3 and 1.0 ms), the await of the lane's answer on a loop
busy with eight streams. The supervisor at N = 4 on the same laptop spends 174 µs of CPU a
request without KV events (0.18.0: 195 µs, −11% from the hand-written frames: short of the 20%
bar) and 320 µs with every prompt keyed locally (bar: 0.18's no-KV cost plus 100 µs, missed:
the precise index's reads and speculation over 150 blocks a request, and the prompt in each
`Admit`). Q14 stays open.

**0.19 live** (two RTX A5000, Qwen2.5-14B-Instruct-AWQ, two replicas, the same shared server at a
load average of 31 to 41; W1b′ sized to about 3× the two replicas' KV cache, so 0.18.0's
approximate routing hits 0.27, under the 0.6 that makes it a pressure test; the median of three
interleaved runs for A, of two for B–E: the third round stopped when another user's process
appeared on our GPUs, and the guard ended ours; hit rate is the engines' own
`vllm:prefix_cache_hits_total / queries_total` over each run):

| Workload | A: 0.18.0 approximate | B: 0.18.0 precise (engine `/tokenize`) | C: 0.19 precise (local) | D: C + `kv_overlap` 2 | E: C + `kv_overlap` 4 |
|---|---|---|---|---|---|
| W1b′ (160 groups × 10,000 characters, 32 clients, 1024 requests) | hit 0.272, TTFT p50 2009 ms, p99 6.40 s, 247 tok/s | 0.301, 2724 ms, 7.87 s, 255 | 0.336, 1989 ms, 7.16 s, 266 | 0.236, 2299 ms, 6.73 s, 238 | 0.240, 2378 ms, 6.32 s, 240 |
| W2 (64 conversations × 8 turns, 32 clients) | 0.780, 673 ms, 3.35 s, 689 | 0.724, 800 ms, 5.07 s, 608 | 0.783, 656 ms, 4.17 s, 700 | 0.829, 503 ms, 1.59 s, 781 | 0.730, 746 ms, 3.25 s, 640 |
| W0 (no shared prefix, 16 clients) | 0.918, 64.6 ms, 166 ms, 971 | — | 0.918, 68.2 ms, 192 ms, 959 | — | — |

Against the bars: W1b′ C against A, hit +0.064 (bar +0.05, met), TTFT p50 0.99× (bar 0.85×,
missed), p99 1.12× (bar 1.05×, missed), throughput 1.08× (met); W2, hit +0.003 (bar +0.03,
missed), TTFT p50 0.97× (bar 0.90×, missed); C against B, TTFT p50 0.73× on W1b′ (bar 0.95×, met:
the `/tokenize` round trip is gone, 9% of B's calls timing out at 100 ms); W0, throughput −1.2%
(met), TTFT p50 +3.6 ms (bar +3 ms, missed by the runs' spread). Parity: every recorded body of
three model families tokenised exactly as vLLM's `/tokenize`; no shadow check differed
(`local_mismatch` 0); predicted against reported cached tokens within 1% (bar 10%). The lanes
answered 84% of W1b′'s requests `local_ok` and 16% `local_partial` (a group's first 10,000
characters, encoded in the background), 0.6% `local_busy`; their answer's p50 on the busy
gateway 1.9–2.2 ms, p99 70–142 ms (bar 1 ms, missed: the gateway's own loop under 32 clients).
So `kv_events` stays opt-in, as in 0.17 and 0.18, and `kv_overlap` weighs 0 by default; what
0.19 removes is the precise route's 21 ms engine call (B against C), which is what a server that
turns `kv_events` on gains. Not run: the `workers = 4` rows and the server's CPU rigs (the
round was cut by the guard); the laptop's stand.

**What stays Python.** The **coordinator** (registry, placement, idle and scale policy, tokens
and quotas) works at a seconds scale, like the control loops of Ray Serve, Dynamo and LMCache,
none of which was rewritten for speed: it stays Python for good. The **node agent** is process
plumbing with no speed reason to change; a Go agent would only buy a static binary on a node
that needs Python for vLLM anyway, so the only Go agent is the CI-only one that proves the
contract (1.0). Engine adapters, the installer and the stdlib workers stay Python behind their
HTTP contracts; any of them can be replaced by a binary that passes its conformance suite (D16).


*1.0, measured.* N = 1 against 0.19.0 on the overhead rig (median of 3 interleaved runs): TTFT
added p50 −0.06 ms and gateway CPU −0.9% on a quiet laptop, −0.3 ms and −3.8% on a loaded server
(load average 22): within the bound (≤ 0.2 ms, ±3%; the server's CPU moved in the cheaper
direction, within its noise). Live on two RTX A5000, a rolling upgrade of two node agents (16
clients, 6 minutes) failed none of 4,124 requests, and a recycle of four gateway workers under
64 clients took 5.4 s and failed none of 5,549.

*1.1 (native KV), measured.* `tests/fakes/kv_bench.py` on the laptop (Apple silicon), the median
of five interleaved rounds per implementation; the laptop was shared with other work at a load
average of 3 to 20, so only same-round ratios are given as results. A precise route of a 150-block
prompt over two candidates (the lane's keys read, two `run`, one `speculate`): native **0.15×**
Python's time (bar 1/5, met); a lane keying 150 blocks: 0.28×; the agent's keying and the
index's store: **4.1×** 0.17's own ingest rig run in the same rounds (bar 3× its 735,000
blocks/s, met), 3.5× the Python path with the one-pass parse both now share. The ceiling rig at
N = 4 with every prompt keyed locally (a 4,000-character prompt, `kv_bench ceiling`, the median
of three interleaved rounds): the supervisor's CPU a request falls by 16% (1.60 against
1.90 ms with four engines and two clients, 1.66 against 1.99 ms with eight and four). The
absolute bar (274 µs, 0.19's 174 + 100) is **not shown met**: on the shared laptop the rig's
supervisor spends about five times 0.19's figures with either implementation, and what remains
beside the index (the `Admit` frames with their prompt, the event loop) is the larger part, so
§10 Q14 stays open. Every routing and `kv.v1` vector, and the whole suite, passes on both
implementations; the N = 1 path without KV events differs by one native call a request
(`any_live`), and the overhead rig's runs on the loaded laptop spread wider than its ±0.2 ms
bound in both orders, so that bound is to be rerun on a quiet machine before the release.

*1.1, measured: the Go gateway worker (D44).* The ceiling rig (`tests/fakes/ceiling.py`: the
supervisor and N workers over two `fake-engine` replicas answering one token at once, so the
gateway is all there is to measure; four `bench` processes, 10 s a point at 4, 32 and 128
clients, the peak's median over three interleaved rounds). On the shared Linux server
(2 × 12-core Xeon, no GPU used; the gateway's processes pinned to idle hardware threads, the
engines and `bench` to others):

| Workers | Python: req/s, workers' CPU s / 1000 req, supervisor µs / req | Go: the same | Go ÷ Python |
|---|---|---|---|
| N = 2 | 273, 7.27 s, 1029 µs | 2278, 0.64 s, 412 µs | 8.3× |
| N = 4 | 528, 7.51 s, 906 µs | 2488, 0.79 s, 400 µs | 4.7× |

A Go worker spends about a tenth of a Python worker's CPU a request, and two of them serve
4.3 times what four Python workers do; the bar (≥ 2× N Python workers at the same N) is met at
both. N = 4 adds 9% over N = 2: at about 400 µs a request the supervisor bounds the whole near
2500 req/s here, as section 6.13 predicted, so further gains are Q14's (the admit round trip and
the supervisor's CPU), not the workers'. On a desktop-class Windows PC (20 cores): Python's
workers serve 242 req/s at N = 2 and 4 alike (one accepts, Q17), Go's 4752 and 4710 (19.6×:
every worker accepts, and the supervisor spends 209 µs a request). On the Apple-silicon laptop,
quiet: 524 against 4030 req/s at N = 2 (7.7×). Latency, on the server's overhead rig at N = 2
(2000 streamed requests at concurrency 8, 16 tokens at 200 tokens/s, the median of three
interleaved runs): TTFT added p50 5.96 ms and p99 32.98 ms through the Python workers, 1.46 ms
and 5.14 ms through the Go workers, under the trigger's 10 ms floor. N = 1 is untouched (it has
no workers; the identity golden is unchanged).
---

## 7. Roadmap: from 0.8 to a cluster

Each milestone is small enough to ship alone, keeps the desktop zero-config, and keeps Omnia's
contract. Version numbers are indicative.

| Milestone | Ships | Exit criteria |
|---|---|---|
| **0.9 See it** (shipped in 0.9.0; vLLM's OTLP spans deferred to the node agent, 0.11) | `/metrics` on the gateway (requests, queue waits, loads, placements); request ids end to end; structured logs; vLLM's per-request spans to a local JSON-lines collector; `omnia-infer bench` with TTFT/TPOT/throughput/goodput on one endpoint | a benchmark run is reproducible on CI with a fake engine; the desktop shows no new port |
| **0.10 Let engines batch** (shipped in 0.10.0, review follow-ups in 0.10.1; sleep before unload and SGLang deferred) | engine `batching` capability; vLLM (and SGLang, as a new engine) admitted up to their own sequence limit; `max_replicas` per model in config; gateway-counted load scorer; sleep as a step before unload for engines that support it; `/admin` shows each replica's resolved launch | vLLM throughput at 8 concurrent clients scales with the engine, measured by `bench` |
| **0.11 Agent seam (phase 1)** (shipped in 0.11.0; the idle reaper and `/admin/stop` still stop models directly, and the agent's own free-memory check before a start moves to 0.13) | `NodeAgent` interface and data classes; `LocalAgent` in-process; the engine-adapter contract and a fake engine; normalised engine metrics; `Placement` driven by the coordinator over one agent's inventory; layer tests for the new packages | no behaviour change: the 0.8 placement tests pass unchanged through the interface |
| **0.12 Router pipeline** (shipped in 0.12.0; saturation on engine signals deferred to 0.13's heartbeats, random tie-breaking and weighted-random pickers not built) | filters/scorers/picker as registered plugins; model profiles; approximate prefix-affinity and session-affinity scorers; saturation detector (shadow mode first, then `429`) | with 2 replicas of one model, shared-prefix workloads show higher prefix hit rate and lower TTFT than round robin |
| **0.13 Agents on localhost (phase 2)** (shipped in 0.13.0; the data path goes direct to each replica's port, the agent proxy moving to 0.14 (D3); v1 sends whole snapshots, has only `place`/`unload`, and adopts nothing; the scenario vectors cover the coordinator's side and the swap suite, a test module driven by `OMNIA_INFER_AGENT_COMMAND`, the agent's, so no `omnia-infer conformance` command yet; the `buf` CI job lands in its own change) | `omnia-infer agent`; agent protocol v1 over HTTP on loopback; `serve --agents per-gpu`; agent proxy data path; snapshot-on-subscribe resync; fake-engine cluster in CI with kill, pause and partition tests. **The contract work (D10, D16):** `contracts/omnia/agent/v1/agent.proto` with its descriptor set checked in and the wire dataclasses verified against it; Connect-style paths (`/omnia.agent.v1.AgentControl/...`); conformance vectors and goldens; the process contract (`PROCESS.md`: argv, env, exit codes, signals); `OMNIA_INFER_AGENT_COMMAND` to run any agent executable; `--fake-devices`; `omnia-infer fake-engine` as a command | killing an agent moves its models elsewhere within one lease; no request is lost that had not started; the agent suite passes against the Python agent run as an external process (through `OMNIA_INFER_AGENT_COMMAND`) on Linux, macOS and Windows CI; `buf lint` and `buf breaking` pass |
| **0.14 Remote agents (phase 3)** (shipped in 0.14.0; the agent keeps `--coordinator` rather than `--join`; installs stay the operator's on each node, reported in snapshots; the cluster is homogeneous (one OS and accelerator family, one minor version); `max_gpus` is a cluster-wide cap (D19); no adoption, no mTLS; the fetch, locality, flakiness and engine-suite items move to 0.14.1) | node tokens with rotation; TLS both ways; `[nodes]` and `serve --agents none`; the agent proxy data path with its unsent marker; per-node install state (`installed`) and placement by holdings; host-neutral launch specs (`${OMNIA_HOME}`, `${OMNIA_MODELS}` resolved by the agent); node-qualified device ids; `/admin/nodes` and node metrics; a node agent that never exits when cut off, and sweeps its orphans (Linux) | a two-host cluster serves the catalog; a killed or partitioned node's models move to another node within a lease, with no unstarted request lost; `buf breaking` shows no break from 0.13; the swap suite's node leg passes on Linux, macOS and Windows CI |
| **0.14.1 Node installs** | `fetch`/`prepare` and their job events as additive v1 fields; staged, single-flight fetch with progress-based stall detection, from a peer cache first; locality-aware placement (a node that already has the weights); flakiness score; the engine conformance suite and gauge vectors | weights are fetched from the origin once per cluster; every shipped engine and stdlib worker passes the engine suite |
| **0.15 Route-table seam** (shipped in 0.15.0; the coordinator also serves `Watch` on its control listener, for the swap test's reader; `GET /admin/routes` adds one admin path to the OpenAPI document; admission and the send stay in `ReplicaPool`, on both sides, until 0.18; the engine gauge vectors from 0.14.1 fold in; `bench --overhead` is `bench --baseline-url` and the `tests/fakes/overhead.py` rig) | `omnia.routing.v1`; the gateway reads routes only through a `RouteTableSource` (in-process implementation); routing profiles and admission limits travel in the table; router request and decision vectors in `contracts/conformance/routing/v1/`; `bench --overhead` against `fake-engine`, with its baseline recorded here | a layer test: the gateway imports nothing from the coordinator; gateway tests run against recorded snapshots; the router vectors replay bit for bit; the desktop's `/metrics` and OpenAPI are unchanged |
| **0.16 Tenancy** (shipped in 0.16.0; the production quota path is in process and exact, the HTTP lease client a test fake until 0.18; fairness is applied inside each replica's room (D17 kept), not in a shared per-model room; fair share counts requests, not tokens or slot-seconds; `/admin/tenants` adds admin paths to the OpenAPI document; one scope beyond the list, `models.operate`, so `use` keeps exactly its 0.15 meaning; under tenancy a stream holds its slot to its last chunk. Exit criteria: on fake engines (100 ms requests) a quiet tenant's p99 TTFT stays within 3 service times and it is never refused (without tenancy it is refused or waits over 5); on a real engine (one vLLM replica of 4 slots, 1 to 2 s streams) fair rooms cut a quiet tenant's p99 TTFT from 15.5 s to 1.7 s against a noisy one at 64 clients, and from 5.0 s to 0.94 s at 20, never refusing it, but not to twice its solo p99 (142 ms): with no preemption a newcomer waits for a running stream to end; two gateway processes share one quota in the swap test) | finer scopes; per-token rate limits and quotas, owned by the coordinator and handed to gateways as token-bucket leases (built for N gateways from the start); priority classes; fair queuing | one noisy token cannot raise another token's p99 TTFT beyond its SLO in `bench`; the same quota holds when two gateway instances share it in a test |
| **0.17 Cache-aware** (shipped in 0.17.0, precise routing opt-in: on two replicas under real cache pressure it raised the hit rate by 0.042 and throughput by 5% but cut TTFT p50 only 2%, short of its bar, the engine's `/tokenize` round trip costing most of the saved prefill (section 6.13); three departures: only the CPU tier, through vLLM's own offloading (the disk tier needs LMCache, compiled and not in the engine lock); no tenant salts (vLLM's events cannot be told apart by salt, and question 8 is open); llama.cpp keeps the approximate scorer and session affinity, as it publishes no events; `kv_room` is built and weighs 0 by default) | vLLM KV events → KV block index, relayed by agents as normalised `omnia.kv.v1` events; precise prefix scorer with speculative entries; predicted vs actual cache-hit metrics; KV tier options (CPU, disk) through the engine's connector; render and tokenizer vectors; tokenisation cost in `bench` | prefix-heavy workloads: higher cache hit rate and lower TTFT than 0.12's approximate scorer; the KV-event vectors replay; tokenisation cost measured against its trigger (section 6.13) |
| **0.18 Gateway workers** (shipped in 0.18.0, with seven departures: built ahead of its trigger, by the maintainer's decision, as a design step; admission central in the supervisor (D29) rather than load counts merged by the coordinator, so decisions are exact; `[gateway] workers` / `serve --workers` rather than `--gateways`; late binding not built (it would break `workers = 1`'s byte identity); workers on the supervisor's host only; the wrong-token lockout per worker; a node-proxied replica routes approximately, as a worker tokenises only on replicas it reaches directly. Measured (section 6.13): N = 4 serves 3.0× one process's peak on the fake-engine rig, imbalance ≤ 1.16, N = 1 unchanged; the supervisor's 0.65–0.79 ms a request and the admit round trip's +1.1 ms TTFT miss their bars and meet Q14's trigger; on two GPUs `workers = 1` matches 0.17.0 and `workers = 4` serves W3 (64 clients) at 1.33× the throughput and 0.30× the TTFT p50) | `serve --workers N`: a supervisor and N gateway processes on one shared socket, the route table by long-poll, admission central (section 6.13) | near-linear scaling to N = 4, p50 unchanged at N = 1, a killed worker loses only its own in-flight requests, and the desktop is unchanged |
| **0.19 Router tokenizer** (shipped in 0.19.0, four departures: the lanes are `spawn` processes dialing back on loopback, not a `ProcessPoolExecutor` (its queue cost more per call); `kv_events` stays opt-in and `kv_overlap` weighs 0, their live bars not met (section 6.13); Q14's frame codec built, the route-table memo and coalesced writes not (they ranked below it); the `workers = 4` live rows not run) | the routing process tokenises with the model's tokenizer and template (the `[kv]` extra), the PrefixStore and partial keys, the engine's `/tokenize` as fallback and shadow check; `kv_overlap` and `overlap_credit`; gateway workers send the prompt with `Admit` | every recorded body tokenised exactly as vLLM; no shadow mismatch; the desktop and every pool without KV events unchanged |
| **1.0 Cluster** (shipped in 1.0.0, with these departures: basic autoscaling was already met (scale-up on saturation since 0.10, scale-down by the idle reaper), so nothing was built for it; capacity planning from `bench`, blue/green profile changes and a Helm chart move to 1.x; rolling upgrades of agents hold within a minor version (a node must share the coordinator's `major.minor`, Q16). Built: the compatibility promise (D38: the frozen surfaces, SemVer, deprecations, conformance as the contract, `buf breaking` also against the newest v1.* tag, the HTTP baseline that may only grow), the rolling recycle of gateway workers, and on Windows a rebind of the socket at any worker's exit, which fixes 0.18's broken shared socket (D36), the graceful agent drain (D37). Exit criteria: a rolling upgrade of two node agents under continuous load failed no request (the fake-engine cluster test, and live on two RTX A5000 with Qwen2.5-14B-AWQ: 4,124 requests in 6 minutes, 0 failed, each node drained in 3-4 s, half the throughput while the restarted node's copy started again; a recycle of 4 gateway workers under 64 clients took 5.4 s and failed none of 5,549 requests); a Go agent in 1.4k lines of standard library passes the whole agent swap suite, host and node legs, in CI) | stable agent protocol and route table: `agent.v1`, `routing.v1`, `kv.v1` and `gateway.v1` frozen, `buf breaking` blocking, the conformance suites documented in CONTRIBUTING; rolling recycle of gateway workers; autoscaling (scale up on saturation, down on idle), then capacity planning from `bench` measurements; blue/green profile changes; Helm chart; documented upgrade path | a cluster survives a rolling upgrade of agents with no failed requests; a minimal Go agent (CI-only, never shipped) passes the agent suite |
| **1.1 Pins, speed and native pieces** (shipped in 1.1.0: the dependency manifest, D39, with one release kit per platform; per-machine speed, D40; `extensions/kernels/` and `extensions/<engine>/`, D41; vllm-metal as a Mac engine, first on a Mac's GPU for Qwen3 4B by measurement, D42; the native KV keys and index, D43, the `omnia-infer-kv` wheel on PyPI through the `[kv]` extra; the Go gateway worker, D44. Departures: the qmv4 kernel is installed but off for every model (0.90-0.96× the stock tok/s end to end, short of its 1.03× bar); vllm-metal starts in about 25 s against llama.cpp's 5 s, and a Mac that served the model on llama.cpp must prepare again or keep it with `[backends]`; the Go gateway worker relays embeddings, speech and images to the supervisor rather than re-encoding them, cancels at the supervisor a request whose client left during admission, and falls back to the Python workers when its binary cannot be had rather than refusing to start; 0.19's absolute supervisor bar is still not shown met; the RTX 3060 and two-RTX-A5000 speed rows are not measured) | one dependency manifest (`deploy/deps/manifest.toml`) with generated locks and pins, `omnia-infer deps`, and CI that runs only the tests a pin change reaches; per-machine speed estimates; `extensions/kernels/` and `extensions/<engine>/`; vllm-metal on the Mac; native KV keys; a Go gateway worker | every lock regenerates byte for byte from the manifest (23 of 23, uv 0.12.23) and the catalog and install plans equal their pre-move snapshot; `deps check` offline in under 2 s; the Go gateway worker serves ≥ 2× N Python workers on the ceiling rig (8.3× at N = 2, 4.7× at N = 4 on the shared server) |
| **1.2 Speech models** (shipped in 1.2.0: Parakeet TDT v2 and v3, Distil-Whisper large-v3, medium.en and small.en, Moonshine tiny and base, and a wav2vec2 sounds recogniser, on a Mac first, D45; phonemes and `reference_text` in the transcription API, `capabilities` on every listing row, D46; a Mac's GPU placement sees the machine's real memory use, D47. Departures: Canary-1B-flash is not offered (no public int8 export runs on sherpa-onnx); the smaller gruut-trained sounds model was measured and left out (60% phoneme error against 40%, the same memory); the new engines build for macOS on Apple silicon only; long audio is cut at its quietest 20 ms by a numpy splitter rather than a pinned Silero VAD) | `parakeet_mlx`, `sherpa_onnx` and `wav2vec2_onnx` engines behind the `Recogniser` ABC; espeak-ng and CMU-dictionary G2P; `scripts/bench/stt_models.py` with `--check-fit` | every variant's declared need is at or above its measured peak footprint (section 6.5, "Speech models on a Mac, measured"), and each fits both a 16 GB and an 8 GB Mac's budget |
| **1.3 Hearing hints** (shipped in 1.3.0: `POST /v1/audio/score` and the `score` capability, D48, on both Whisper engines; `GET /v1/audio/neighbours` from a CMUdict and wordfreq table, D48. Departures: neighbours ranked by closeness tier before frequency; English only) | a `Recogniser.score` on faster-whisper and mlx-whisper; `scripts/build/sound_alikes.py` and its table | a TTS "pounce" scored against "pounce" and "pounds" on a Mac's runtime; the table reproduced byte for byte from its sources |
| **1.4 Sounds score** (shipped in 1.4.0: `POST /v1/audio/score` on the wav2vec2 sounds recogniser, the `score` capability on its row, `heard` and per-row `phonemes` in the reply, D49) | a `Recogniser.score_sounds` on `wav2vec2_onnx`, `CtcAlignment` and `PhonemeTokens` | a learner's "pounce" that every Whisper model wrote "Pounds" scores "pounce" above "pounds" on a Mac's runtime |
| **1.5 Live transcription** (shipped in 1.5.0: `WebSocket /v1/audio/stream`, the `stream` capability with `stream_languages`, `language_unsupported`, the `nemo` engine and Nemotron Speech Streaming on CUDA, D50. Departures: on a Mac the cache-aware decoder lost to decoding the utterance again (Metal's local attention is slow), so `auto` redecodes there; no model streams Vietnamese; the `nemo` engine builds for Linux with CUDA only) | a `Streamer` per utterance in the speech worker (`RedecodeStreamer`, `NemoCacheAwareStreamer`, `ParakeetMlxStreamer`), `StreamSessions` on the worker, `TranscriptStreamSession` and `SocketGuard` on the gateway, a WebSocket tunnel in the Go worker, `scripts/bench/stt_streaming.py` | the first partial within 0.5 s of the first audio and the final within 0.3 s of `finish` on a Mac's runtime, at the whole pass's word error rate |
| **1.6 Text off a page** (shipped in 1.6.0: `POST /v1/ocr`, the `ocr` kind, the `rapidocr` engine with PP-OCRv6 small and Apple's Vision on macOS, D51. Departures: Vietnamese only on macOS (PP-OCRv6's small recogniser loses its diacritics); no GPU build (a page takes about a second on a CPU); a PDF's own text layer is not read, every page is recognised) | a `Reader` ABC in a new OCR worker (`RapidOcrReader`, `AppleVisionReader`), a `ReadingOrder` (straighten, XY-cut, paragraphs), `scripts/bench/ocr_engines.py`, CI's `OCR worker` legs | a scanned two-column page reads in order, every paragraph found, under 1 % CER and 2 s a page on a CPU |
| **1.7 Speech or noise** (shipped in 1.7.0: `WebSocket /v1/audio/activity`, the `vad` kind, the `silero` engine with Silero VAD, D52. Departures: measured on a Mac only; the worker's tests ran on the real model on Linux and Windows) | a `VoiceDetector` ABC in a new voice-activity worker (`SileroDetector`), a `WorkerStream` and an `AudioSocket` shared with live transcription | an answer within 50 ms of its sound on a Mac's runtime; no start on kept recordings where nobody spoke that a rule-based gate starts on, and no word lost |
| **1.8 The tree is the flow** (shipped in 1.8.0: D54, and with it VieNeu-TTS in VietTTS' place, D53; Apple's Vision an engine of its own; `guidance` for pictures; NeMo's missing package) | one folder per box, one folder per engine; the request's `Pipeline`; `extensions/omnia_ext`; the architecture's rules as tests | the same command lines, answers, metrics and contracts as 1.7.2, but for what the CHANGELOG names; no answer slower beyond the noise of its own runs |
| **1.x Specialise** | P/D disaggregation profile (vLLM connectors, compatibility checks, explicit transfer parameters); speculative decoding presets; multimodal pipelines and encode caching; GIE endpoint-picker adapter (Envoy ext-proc over gRPC: an optional extra, never on the desktop); kernel packs, the declarative kernel registry and the spec-driven kernel test/benchmark harness; a native gateway spike behind `routing.v1` and `gateway.v1`, swapped in as the gateway worker through `OMNIA_INFER_GATEWAY_COMMAND` (`PROCESS.md`), only if the 0.18 numbers call for it (Q14 first) | each lands only with a `bench` result showing its gain on target hardware; a native gateway passes the gateway suite and beats N Python workers on `bench --overhead` |

The desktop path at every milestone: `omnia-infer serve` with no flags, one process, the same
ports, the same files in the home. Omnia (the Anki add-on) keeps installing and running
omnia-infer locally exactly as today.

---

## 8. How other open-source servers do it

A deeper survey (every component of 25 systems: language, concurrency model, the channel between components, and a request-flow diagram per system) is in [research/components-and-languages.md](research/components-and-languages.md); it is the evidence behind section 6.13 and decisions D10 and D16, which live here.

omnia-infer sits between two families of projects. **Desktop hubs** (Ollama, LocalAI, llama-swap,
llama.cpp's router mode) are good at one machine: pull, lazy load, unload when idle. **Cluster
stacks** (llm-d, Dynamo, vLLM's production stack, SGLang's gateway, KServe, Ray Serve) are good at
many replicas: cache-aware routing, disaggregation, autoscaling. The design above takes the
desktop hub's behaviour as its zero-config floor and the cluster stacks' patterns as its ceiling.
The table is a snapshot from public documentation, brought up to date at 0.12.0 with the
research (sources read in December 2026); projects in this space change monthly, and a "(?)"
marks what could not be confirmed. The first row is omnia-infer itself (as of 0.12), as the
reference; the other rows run from the system that differs from it most to the one closest to
it, and each says how, the biggest difference first. The concurrency column names the languages
and how the parts run and talk; it is what section 6.13's policy was drawn from.

| System | How it differs from omnia-infer (biggest difference first) | Concurrency model / languages | Routing and scheduling | Multi-node | KV cache | P/D | Multimodal | Model management | Footprint |
|---|---|---|---|---|---|---|---|---|---|
| **omnia-infer** (this repository, 0.12) | — (the reference row) | Python: one asyncio gateway (FastAPI on uvicorn), no threads on the hot path; a process per model, over loopback HTTP + SSE | one gateway; per model and mode a pool of replicas (one by default; `[replicas."<id>"] max` adds more on free GPUs under load), each with its own slots and FIFO waiting room, admitted up to the engine's own limit (llama.cpp `-np`, vLLM `--max-num-seqs`); with several replicas a filter → scorer → picker router (approximate prefix affinity, session affinity, load) and a saturation detector (shadow, or `429`); placement packs models onto at most `max_gpus` GPUs: best fit, a new GPU, unload an idle model, partial offload, drain a busy one; KV-aware sizing from the GGUF header, vLLM counted at its real share of the card; no precise, KV-event routing yet (0.17) | no; planned as a coordinator with node agents (0.13 localhost, 0.14 remote) | the engine's own (llama.cpp slots, vLLM prefix caching); per-model window, slots and KV cache type (`[context."<id>"]`) | no (1.x) | text, embeddings, speech-to-text, text-to-speech and images, each kind by its own engine (llama.cpp, vLLM, MLX, faster-whisper, Kokoro, Piper, VietTTS, ONNX embeddings, diffusers) | pinned catalog (sha256 per file and platform) plus hand entries; explicit install per mode; load on the first request, idle unload; CPU or GPU chosen per request (`X-Omnia-Mode`); per-engine environments built on demand from lock files | one Python process (FastAPI) plus a subprocess per model; Windows, macOS, Linux; zero-config on a desktop; scoped tokens, `/metrics`, `bench` |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Not a server at all: a KV-cache transfer and storage library (RDMA, multi-NIC, distributed DRAM/SSD store with leases); it hosts no model, speaks no API and manages no lifecycle; datacenter networking is its premise, while omnia-infer serves requests on one machine and leaves the KV cache to each engine. | C++ transfer engine and store master (coroutine RPC); Python bindings through nanobind; a Rust store client | KV-centric scheduling (in the paper); an indexer service for KV-aware routing | yes (RDMA, multi-NIC) | distributed DRAM/SSD KV store with leases and pins | yes (transfer engine) | encoder separation | n/a | C++/Python library used by vLLM, SGLang, LMCache |
| [LMCache](https://github.com/LMCache/LMCache) | A KV-cache layer beside an engine, not a server of models: since v0.5.7 only a separate process per node (the in-engine mode was dropped), reached through the engine's KV connector; no API, no routing, no model install or load; it adds what omnia-infer lacks entirely (KV tiers GPU → CPU → disk → remote, reuse of non-prefix text, KV transport for P/D); for omnia-infer it would be a connector of the vLLM engine plus a process the node agent runs, not a peer. | a Python server process per node with CUDA/C++ kernels; the engine's connector calls it over gRPC, GPU KV shared by CUDA IPC | not a router; a controller exposes where KV lives | yes (shared remote tiers, peer-to-peer) | GPU → CPU → disk → remote; reuse of non-prefix text | yes (transport mode) | n/a | n/a | a Python server process per node (CUDA/C++ kernels), called by the vLLM or SGLang connector |
| [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) | A Kubernetes routing specification: the `InferencePool` API, a lightweight reference endpoint picker and a conformance suite (since v1.6 the full picker, with flow control, lives in llm-d); it hosts no model and needs an Envoy-class gateway, CRDs and pods; omnia-infer runs the models itself in one process with no cluster; what they share is the routing shape (filter → scorer → picker, queue-depth and KV metrics) that omnia-infer's 0.12 router copies in-process. | a Kubernetes spec; an Envoy-class gateway (C++) asks a Go picker per request over ext-proc gRPC streams | Envoy ext-proc asks an endpoint picker per request; model-server protocol of queue depth, KV utilisation, LoRA gauges; saturation detection and flow control now come with llm-d's picker | Kubernetes-wide | routing only (prefix-aware scoring) | through picker plugins | gateway-agnostic | `InferencePool` (GA) groups the pods of one model | CRDs + picker deployment, any conforming gateway |
| [LiteLLM proxy](https://github.com/BerriAI/litellm) | A gateway to remote providers: it runs no model and owns no GPU, while omnia-infer installs weights and engines and places them on local devices; it needs Postgres and Redis for keys and budgets (omnia-infer: scoped tokens in a file, no budgets); a Rust gateway core is in beta (its fast path covers `/v1/messages` only); the only overlap is the OpenAI-shaped API and per-key access. | Python asyncio (FastAPI), N worker processes sharing Redis; a Rust (axum) gateway in beta | provider router: shuffle, least busy, latency-, usage- and cost-based; fallbacks and retries | stateless replicas sharing Redis | none (a gateway, not a server) | no | passes through image, audio, embeddings APIs | declared deployments; virtual keys, budgets | Python + Postgres + Redis; Rust gateway in beta |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | A datacenter system: multi-node by design, disaggregated prefill/decode with planners, KV moved by NIXL and offloaded through LMCache or FlexKV (its own KV block manager was removed in v1.7), request migration; Rust and Python with a Kubernetes operator, etcd for discovery and NATS only as an option, NVIDIA-first; omnia-infer is one node, any vendor including Apple and plain CPU, no P/D, no KV tiers; both let the engines do the model math. | Rust frontend and router (tokio) + Python engine workers (PyO3); TCP + msgpack request plane, ZMQ events; Go operator | Rust frontend with a KV-aware router (overlap and load) | yes, core design | the engines' own; offload through LMCache or FlexKV (KVBM removed in v1.7); NIXL transfer | yes, with planners sizing each phase | vision, diffusion, audio through engines | weight streaming, LoRA, request migration | Rust + Python; Kubernetes operator; etcd (or Kubernetes) for discovery, NATS opt-in |
| [llm-d](https://github.com/llm-d/llm-d) | Kubernetes only, one model per pool scaled to many replicas, while omnia-infer fits many models onto few GPUs and swaps them in and out; llm-d routes on a precise prefix index fed by engine KV events, runs P/D first-class and autoscales on its picker's metrics, none of which omnia-infer does yet; omnia-infer adds what llm-d leaves to others: installing engines and weights, CPU mode, speech, TTS and images. | Envoy (C++) + a Go picker, a goroutine per ext-proc stream; Python vLLM pods; a Go P/D sidecar over HTTP | endpoint picker (`llm-d-router`, formerly the inference scheduler, with the KV indexer inside): filter → weighted scorers → picker; prefix, load, latency-predicting scorers; flow control with priority and fairness | yes (Kubernetes, LeaderWorkerSet) | precise prefix index from engine KV events; CPU/disk tiers through vLLM and LMCache | yes, first-class (decode-side sidecar pulls prefill KV); E/P/D experimental | engine-dependent | declarative, Kubernetes resources; autoscaling by KEDA on the picker's metrics (the variant autoscaler is deprecated) | Kubernetes only (Gateway API, Helm) |
| [KServe](https://github.com/kserve/kserve) | A Kubernetes operator: every model is a resource scaled by pods, to zero when idle; omnia-infer scales by loading and unloading processes inside one gateway with no cluster; KServe pulls from storage URIs and covers classic predictors (scikit-learn, XGBoost), omnia-infer installs pinned engines and weights and covers text, speech, TTS, embeddings and images. | Go controller; Python model servers (FastAPI, worker processes); LLM routing by a Go picker | LLM service delegates routing to a GIE or llm-d endpoint picker | yes (Kubernetes) | prefix-aware routing, offload via the picker's stack | yes (separate prefill pool) | classic predictor API covers non-LLM models | storage URIs, local model cache, scale to zero | Kubernetes operator |
| [Ray Serve LLM](https://docs.ray.io/en/latest/serve/llm/index.html) | Needs a Ray cluster as its runtime, and autoscales replicas across nodes; omnia-infer has no framework dependency and one node; Ray Serve serves multi-LoRA apps, omnia-infer serves no LoRA; both are Python and both run replicas of one model (omnia-infer within one machine's GPUs), but omnia-infer also packs different models onto shared GPUs and swaps them on demand. | Python asyncio actors (controller, proxy, replicas) on Ray's C++ core: gRPC, cloudpickle | Ray Serve router with prefix-aware option | yes (Ray cluster) | engine and connector features | yes (via vLLM connectors) | through vLLM | multi-model and multi-LoRA apps, autoscaling | Python on Ray; KubeRay |
| [vLLM](https://github.com/vllm-project/vllm) + [production stack](https://github.com/vllm-project/production-stack) | vLLM is an engine serving one model per server, and omnia-infer starts it as one of its engines (since 2026 an opt-in Rust frontend can replace its Python API servers); the production stack routes across many vLLM pods (prefix-, KV- and session-aware) on Kubernetes with Helm, while omnia-infer routes between models and CPU/GPU modes on one machine, packs several models per GPU, and serves kinds vLLM does not (TTS, image generation) with other engines. | Python asyncio API servers (N processes) or an opt-in Rust frontend, over ZMQ + msgpack to a Python engine-core process; stack router Python asyncio | engine: token-budget scheduler with continuous batching and chunked prefill; stack router: round robin, session, load-, prefix- and KV-aware logics; `vllm-project/router` is a Rust fork of SGLang's gateway | Kubernetes; engine-level TP/PP/DP/EP (Ray for multi-node) | automatic prefix caching (chained block hashes), KV events, offloading connector, LMCache | yes, via KV connectors (NIXL, Mooncake, LMCache) | vision LLMs, Whisper; more through companion projects (?) | one model per server; sleep/wake; runtime LoRA | Python engine, opt-in Rust frontend; Helm chart for the stack |
| [vllm-metal](https://github.com/vllm-project/vllm-metal) | vLLM's community plugin for Apple silicon: upstream vLLM's API server, scheduler and paged block manager over mlx-lm's model layers, with its own paged attention kernels on Metal; like vLLM, one model per server, and since 1.1 one of omnia-infer's Mac engines (D42), which starts it on MLX's own 4-bit weights; omnia-infer adds what it leaves out: several models and kinds on one Mac, lazy load and idle unload, CPU mode, tokens. | Python, vLLM's processes (an API server over ZMQ to an engine-core process); MLX and Metal kernels underneath | vLLM's continuous batching and chunked prefill | no | paged KV in unified memory, sized by `--kv-cache-memory-bytes` or a share of Metal's working set; prefix caching | no | vision and speech models, image generation through vLLM-Omni | one model per server; sleep mode | a pip install (vLLM's macOS wheel plus its own); macOS 15 on Apple silicon |
| [SGLang](https://github.com/sgl-project/sglang) + its router (`sgl-router`) | Like vLLM, an engine for one model per server, here with a Rust router doing cache-aware routing over a radix tree per worker and HiCache tiers (its larger model gateway left the repository as SMG, the Shepherd Model Gateway); omnia-infer's cache-aware routing is approximate (0.12; precise from engine KV events in 0.17) and it does not ship SGLang as an engine yet; omnia-infer's own job (installing, placing and swapping many models of several kinds) is outside SGLang's scope. | Python processes (tokenizer, scheduler, detokenizer) over ZMQ IPC, pickle by default; Rust router (tokio) | Rust `sgl-router`: cache-aware (radix tree per worker, from KV events or request history), power of two, round robin; falls back to load balancing when imbalanced | yes (data-parallel workers, Kubernetes discovery) | RadixAttention; HiCache GPU → host → shared storage | yes (Mooncake or NIXL transfer) | vision LLMs; diffusion models | one model per server; the router can front several | pip wheel + Rust binary |
| [Hugging Face TGI](https://github.com/huggingface/text-generation-inference) | One model per server with tensor parallelism only, and archived (its last release was v3.3.7, December 2025); omnia-infer manages many models, their installs and lifecycle, and several kinds; omnia-infer does not use TGI as an engine for that reason. | Rust router (tokio) + Python model shards over gRPC on Unix sockets | single server, continuous batching | tensor parallel only | prefix caching | no | vision LLMs | one model per server | Rust + Python container; archived, users pointed to vLLM/SGLang |
| [Triton Inference Server](https://github.com/triton-inference-server/server) | The closest datacenter system in spirit (many models, explicit load/unload, several instances per GPU, any framework including ASR and TTS), but: a C++ server with a model repository and a config file per model, backends shipped in containers instead of per-engine environments built from pinned lock files; it batches in the server, omnia-infer leaves batching to the engines; no load on first request or idle unload by default, while omnia-infer loads lazily and reaps idle models; GPU-server oriented, omnia-infer runs zero-config on a desktop (Windows, macOS, Linux). | C++ core with threaded per-model schedulers; Python backends as stub processes over shared memory | dynamic batching, ensembles and scripted pipelines; no cache-aware routing | via backends | through its LLM backends | no (moved to Dynamo) | any framework: vision, ASR, TTS pipelines | model repository; explicit load/unload API; several instances per GPU | C++ server, containers |
| [Xinference](https://github.com/xorbitsai/inference) | Supervisor and workers across machines (omnia-infer: one node until the agent milestones, 0.13–0.14); a large built-in registry of models and engines launched and terminated explicitly, while omnia-infer installs from a pinned catalog (sha256 per file and platform) and loads on the first request, unloading when idle; omnia-infer places models itself (packing onto at most `max_gpus` GPUs with partial offload and FIFO draining) and lets each request pick CPU or GPU; both serve many kinds (text, embeddings, speech, images) from Python. | Python asyncio actors (Xoscar), a subprocess per model; actor RPC with cloudpickle | supervisor dispatches to workers by model id | yes (supervisor/workers) | engine-dependent | no (?) | LLM, embeddings, rerank, image, STT/TTS | built-in model registry; launch/terminate; several models per GPU | Python; pip, container, Helm |
| [Ollama](https://github.com/ollama/ollama) | One Go binary with its own model registry and format, running GGUF models in an upstream `llama-server` child process over loopback HTTP (since v0.30) and safetensors models in its own Go + cgo MLX runner; omnia-infer is Python, runs several engines (llama.cpp, vLLM, MLX, faster-whisper, Kokoro, Piper, VietTTS, ONNX embeddings, diffusers) from pinned upstream files, so it also serves speech, TTS and images; omnia-infer packs models across several GPUs with partial offload and lets each request choose CPU or GPU, and guards every route but `/health` with scoped tokens (Ollama has no auth); alike: lazy load, keep-alive unload, a cap on what is loaded, memory-aware eviction. | Go, a goroutine per request; GGUF in an upstream llama-server child (C++) over loopback HTTP; safetensors in a Go + cgo MLX runner | local scheduler; no cluster routing | no | per-model context reuse | no | vision; image generation experimental (?) | registry pull, keep-alive TTL, a cap on loaded models, memory-aware eviction | a Go binary with a bundled `llama-server` |
| [llama-swap](https://github.com/mostlygeek/llama-swap) | A proxy that starts one command per model and swaps them by name (groups can run together), with a TTL; it installs nothing and does not measure memory, while omnia-infer installs engines and weights and places models by measured device memory across GPUs; omnia-infer serves non-text kinds and per-request CPU/GPU modes; alike: one process per model, swap on demand, idle unload. | Go reverse proxy; an upstream process per model over HTTP | proxy picks an upstream command by model name; groups run together | no | upstream's own | no | any OpenAI-shaped upstream | a command per model, TTL unload | single Go binary |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) | Its router mode is omnia-infer's text path in miniature (a child process per model, autoload, LRU, a cap on loaded models), but for llama.cpp and GGUF only; omnia-infer adds other engines and kinds (vLLM, speech, TTS, images), installs the engine build and weights for each platform, places models across several GPUs with partial offload and FIFO draining, offers CPU or GPU per request, and has scoped tokens; omnia-infer uses llama.cpp as its own portable text engine. | C++: an HTTP thread pool + one main-loop thread over the slots; router mode: a child process per model over loopback HTTP, stdio control | single model, or router mode: each model in a child process | RPC back end for split offload | slot save/restore, prompt cache reuse | no | vision and audio input | router mode: models directory, autoload, LRU, cap on loaded models | single C++ binary |
| [LocalAI](https://github.com/mudler/LocalAI) | The closest overall: many kinds (text, vision, images, STT, TTS, embeddings), backends downloaded on demand separately from models, idle and LRU eviction, a model gallery; the differences are a Go binary with OCI backend artifacts against Python with per-engine environments built from pinned lock files, a gallery against a pinned catalog with sha256 per file and platform, distributed workers joined by libp2p invite links or a PostgreSQL + NATS distributed mode (omnia-infer: one node for now), and omnia-infer's explicit GPU policy (pack onto at most max_gpus GPUs, partial offload, FIFO drain) and per-request CPU/GPU mode. | Go, goroutines; a backend process per model over gRPC (`backend.proto`), backends in C++, Python, Go or Rust | dispatch by model name to backend processes | libp2p workers, or a PostgreSQL + NATS distributed mode | backend-dependent | no | text, vision, image, STT, TTS, embeddings | model gallery; backends downloaded on demand as OCI artifacts; idle and LRU eviction | single Go binary / container |

### 8.1 Request flow, system by system

One diagram per system, in the table's order, drawn the same way so they compare at a glance:
a request enters on the left and reaches an engine on the right; solid arrows carry requests,
dotted arrows are control, discovery or storage. Each is simplified from public documentation;
a "(?)" marks what could not be confirmed.

#### omnia-infer (0.12)

```mermaid
flowchart LR
    c["client<br/>(Omnia, OpenAI SDKs)"] -->|"/v1 + X-Omnia-Mode"| gw["gateway (FastAPI)<br/>token + scope · request id · /metrics"]
    gw --> mm["model manager<br/>model id + CPU/GPU mode"]
    mm --> pool["pool per model and mode<br/>router: filter → score → pick<br/>(more replicas on free GPUs under load)"]
    pool -->|"cold"| pl["placement, at most max_gpus<br/>best fit → new GPU → unload idle<br/>→ partial offload → drain busy"]
    pl --> w["replica: worker subprocess<br/>its own slots + FIFO waiting room<br/>in its engine's own environment"]
    pool -->|"warm"| w
    w --> e["engine<br/>llama.cpp · vLLM · MLX · faster-whisper · mlx-whisper<br/>Kokoro · Piper · VietTTS · ONNX embeddings · diffusers"]
    cat[("pinned catalog + installed weights<br/>sha256 per file and platform")] -.-> pl
    reap["idle reaper"] -.->|"unload"| w
```

#### Mooncake

```mermaid
flowchart LR
    pf["prefill engine<br/>(vLLM, SGLang)"] -->|"put KV"| te["Transfer Engine<br/>RDMA · multi-NIC · TCP"]
    te --> st[("Mooncake Store<br/>distributed DRAM / SSD<br/>leases · pins · replicas")]
    dc["decode engine"] -->|"get KV"| te
    meta[("metadata service")] -.- st
    rt["KV-aware router (external)"] -.->|"where is this prefix?"| idx["indexer"]
    idx -.- st
```

#### LMCache

```mermaid
flowchart LR
    c["client"] --> e["engine<br/>(vLLM, SGLang)"]
    e <-->|"KV connector · gRPC<br/>GPU KV by CUDA IPC"| lm["LMCache server<br/>(own process per node)"]
    lm <--> cpu[("CPU RAM")]
    lm <--> disk[("local disk")]
    lm <--> rem[("remote cache server<br/>Redis · Mooncake · ...")]
    ctl["controller<br/>lookup · move · pin"] -.-> lm
    rt["router (external)"] -.->|"where is the KV?"| ctl
```

#### Gateway API Inference Extension

```mermaid
flowchart LR
    c["client"] --> gw["Gateway<br/>(Envoy-based: kgateway, Istio, GKE ...)<br/>HTTPRoute → InferencePool"]
    gw <-->|"ext-proc, per request"| epp["endpoint picker<br/>lightweight reference EPP<br/>(full one: llm-d-router)<br/>filter → score → pick"]
    gw --> pods["model-server pods<br/>vLLM · SGLang · Triton"]
    pods -.->|"queue depth · KV use · LoRA"| epp
    crd[("CRDs<br/>InferencePool · InferenceObjective")] -.-> epp
```

#### LiteLLM proxy

```mermaid
flowchart LR
    c["client<br/>(virtual key)"] --> px["LiteLLM proxy<br/>auth · budgets · rate limits"]
    px --> rt["router<br/>least busy · latency · usage · cost<br/>fallbacks · retries"]
    rt --> cloud["cloud providers<br/>OpenAI · Anthropic · Azure · Bedrock ..."]
    rt --> self["self-hosted servers<br/>vLLM · Ollama · ..."]
    db[("Postgres<br/>keys · spend")] -.- px
    rd[("Redis<br/>shared counters")] -.- rt
```

#### NVIDIA Dynamo

```mermaid
flowchart LR
    c["client"] --> fe["frontend (Rust)<br/>OpenAI API · tokenise"]
    fe --> rt["KV-aware router<br/>prefix overlap + load"]
    rt --> pw["prefill workers"]
    rt --> dw["decode workers<br/>vLLM · SGLang · TRT-LLM"]
    pw -->|"KV via NIXL"| dw
    dw <--> kv[("KV offload<br/>LMCache · FlexKV")]
    dw -.->|"KV events"| rt
    pl["planner<br/>sizes each pool"] -.-> pw & dw
    disc[("etcd discovery · ZMQ events<br/>(NATS opt-in)")] -.- rt
```

#### llm-d

```mermaid
flowchart LR
    c["client"] --> gw["Gateway (Envoy)"]
    gw <-->|"ext-proc"| epp["llm-d-router (EPP)<br/>prefix · load · predicted-latency scorers<br/>priority and fairness"]
    gw --> d["decode pod (vLLM)<br/>+ routing sidecar"]
    d -->|"needs prefill"| p["prefill pod (vLLM)"]
    p -->|"KV via NIXL"| d
    d & p -.->|"KV events"| idx["KV-cache index<br/>(inside the router)"]
    idx -.-> epp
    as["KEDA<br/>(on the picker's metrics)"] -.-> d & p
```

#### KServe

```mermaid
flowchart LR
    c["client"] --> gw["Gateway<br/>+ inference extension picker"]
    gw --> pool["vLLM pods<br/>(prefill and decode pools)"]
    c -->|"predictor API v1 / v2"| isvc["InferenceService<br/>scikit-learn · XGBoost · Triton"]
    ctl["KServe controller<br/>LLMInferenceService · InferenceService"] -.->|"deploy · scale, to zero"| pool & isvc
    st[("storage URI<br/>local model cache")] -.->|"weights"| pool
```

#### Ray Serve LLM

```mermaid
flowchart LR
    c["client"] --> ing["OpenAI ingress<br/>(a Serve deployment)"]
    ing --> rt["request router<br/>power of two · prefix-aware"]
    rt --> rep["LLM server replicas<br/>vLLM engine · LoRA adapters"]
    as["Serve autoscaler"] -.->|"add · remove replicas"| rep
    ray[("Ray cluster<br/>GCS · placement groups")] -.- rep
```

#### vLLM + production stack

```mermaid
flowchart LR
    c["client"] --> rt["stack router<br/>round robin · session · prefix · KV-aware"]
    rt --> a["vLLM pod A<br/>(model X)"]
    rt --> b["vLLM pod B<br/>(model X)"]
    a --> sch["scheduler<br/>continuous batching · chunked prefill"]
    sch --> kv[("paged KV<br/>automatic prefix cache")]
    kv -.- lm[("LMCache<br/>(optional)")]
    obs["Prometheus · Grafana"] -.-> a & b
```

#### vllm-metal

```mermaid
flowchart LR
    c["client"] --> api["vLLM API server"]
    api -->|"ZMQ"| core["engine core<br/>continuous batching · chunked prefill"]
    core --> mlx["mlx-lm layers<br/>(MLX on Metal)"]
    core --> attn["paged attention<br/>Metal kernels"]
    attn --> kv[("paged KV<br/>unified memory")]
```

#### SGLang + sgl-router

```mermaid
flowchart LR
    c["client"] --> gwy["sgl-router (Rust)<br/>cache-aware: a radix tree per worker<br/>load balancing when imbalanced"]
    gwy --> w1["SGLang worker<br/>RadixAttention · continuous batching"]
    gwy --> w2["SGLang worker"]
    w1 <--> hc[("HiCache<br/>GPU → host → shared storage")]
    gwy -.->|"P/D mode"| pf["prefill worker"]
    pf -->|"KV via Mooncake or NIXL"| w2
```

#### Hugging Face TGI

```mermaid
flowchart LR
    c["client"] --> rt["router (Rust)<br/>queue · continuous batching<br/>token budget"]
    rt -->|"gRPC"| s0["model shard 0 (Python)"]
    rt -->|"gRPC"| s1["model shard 1"]
    s0 <-->|"tensor parallel"| s1
```

#### Triton Inference Server

```mermaid
flowchart LR
    c["client"] -->|"HTTP / gRPC (KServe v2)<br/>OpenAI frontend (?)"| tr["Triton server (C++)"]
    tr --> sch["per-model scheduler<br/>dynamic batching · sequence batcher"]
    sch --> inst["model instances<br/>(several per GPU)"]
    inst --> be["backends<br/>TensorRT · ONNX · PyTorch · Python<br/>vLLM · TRT-LLM"]
    repo[("model repository<br/>a config per model")] -.->|"load / unload API"| tr
    ens["ensembles · scripted pipelines"] -.-> sch
```

#### Xinference

```mermaid
flowchart LR
    c["client"] -->|"OpenAI API · REST"| sup["supervisor<br/>model registry · dispatch by model id"]
    sup --> wa["worker, node A"]
    sup --> wb["worker, node B"]
    wa --> ma["model actor<br/>vLLM · llama.cpp · transformers · SGLang"]
    wb --> mb["model actor<br/>embeddings · rerank · image · audio"]
    op["launch / terminate<br/>(explicit)"] -.-> sup
```

#### Ollama

```mermaid
flowchart LR
    c["client"] -->|"Ollama API · OpenAI API"| srv["ollama serve (Go)"]
    srv --> sch["scheduler<br/>fit in VRAM · evict LRU<br/>keep-alive TTL · max loaded"]
    sch -->|"loopback HTTP"| run["runner child process<br/>upstream llama-server (GGUF)<br/>or Go + cgo MLX runner"]
    reg[("registry pull<br/>blobs + manifests")] -.-> sch
```

#### llama-swap

```mermaid
flowchart LR
    c["client"] --> px["llama-swap proxy (Go)<br/>reads the model name"]
    px -->|"swap: stop current,<br/>start its command"| up["upstream server<br/>llama-server · vLLM · any OpenAI-shaped"]
    cfg[("config<br/>a command per model · groups")] -.-> px
    ttl["TTL"] -.->|"unload"| up
```

#### llama.cpp server (router mode)

```mermaid
flowchart LR
    c["client"] --> rtr["llama-server<br/>(router mode)"]
    rtr -->|"autoload · LRU · max loaded"| ch["child llama-server per model<br/>slots · continuous batching"]
    dir[("models directory<br/>(GGUF)")] -.-> rtr
    ch <--> sl[("slot save / restore<br/>prompt cache")]
    rpc["RPC back end<br/>(split offload)"] -.-> ch
```

#### LocalAI

```mermaid
flowchart LR
    c["client"] -->|"OpenAI API and others"| api["LocalAI (Go)<br/>dispatch by model name"]
    api --> be["backend process (gRPC)<br/>llama.cpp · vLLM · whisper · piper · diffusers"]
    wd["watchdog<br/>idle + LRU eviction"] -.-> be
    gal[("model gallery")] -.-> api
    oci[("backends as OCI artifacts<br/>downloaded on demand")] -.-> be
    p2p["distributed workers<br/>libp2p · or PostgreSQL + NATS"] -.-> api
```

### 8.2 What omnia-infer takes, and what it leaves

- **From the desktop hubs (Ollama, LocalAI, llama-swap, llama.cpp router mode):** keep what 0.8
  already does like them (a process per model, lazy load, idle TTL, LRU room-making, a cap on
  what is held) and keep their single-command install. LocalAI's "backends are downloadable
  artifacts, separate from models" matches our per-engine envs. *Leave:* a proprietary model
  format or registry as the only source; we stay on pinned upstream files.
- **From Triton:** an explicit load/unload control API and a clear model-repository convention
  for non-LLM models (speech, images). *Leave:* its LLM path; the LLM engines do that better.
- **From the Gateway API Inference Extension and llm-d:** the filter → scorer → picker pipeline,
  the model-server metrics contract (queue depth, running requests, KV utilisation), saturation
  detection, priority and fairness flow control, and the decode-first P/D flow. *Leave:*
  Kubernetes as a requirement; we implement the same pipeline in-process and offer a picker
  adapter for Kubernetes users.
- **From SGLang's gateway and vLLM's production stack:** cache-aware routing that falls back to
  load balancing above an imbalance threshold, and approximate prefix routing before precise.
  *Leave:* moving tokenisation into the gateway before scale demands it.
- **From Dynamo, LMCache and Mooncake:** the tier vocabulary (GPU → CPU → disk → remote), KV
  events as the source of truth for the router's index, leases and pins for in-use cache
  entries. *Leave:* RDMA-only transports and vendor-specific pieces as dependencies; they are
  options for the cluster milestones only.
- **From Xinference:** the supervisor/worker split with dispatch by model id, the closest
  existing match to the coordinator/agent design; and multi-kind support (speech, images) as a
  first-class concern. *Leave:* coupling to particular engines in the core.
- **From LiteLLM:** per-key budgets and fallback chains, useful if omnia-infer ever fronts a
  cloud provider beside local models. *Leave:* mandatory databases on the desktop.
- **From Ray Serve and KServe:** declarative model specs and scale-to-zero autoscaling.
  *Leave:* a cluster framework as a runtime dependency.
- **Avoid as engines:** TGI (archived) and forks with copyleft licences that would
  constrain redistribution.

---

## 9. Key design decisions and trade-offs

**D1. Process-level cluster simulation (coordinator + node agents) rather than a cluster
framework.** *For:* one code path from desktop to cluster; testable on one box and in CI with
failure injection; no heavy dependency (Ray, Kubernetes) for the common case. *Against:* we
write leases, reconciliation and retries ourselves; mitigated by keeping the protocol small
(five commands, three report kinds) and the agent the source of truth.

**D2. Agent-initiated control channel.** *For:* works through NAT and tunnels; the coordinator
never needs inbound reachability to nodes; one connection per agent. *Against:* the coordinator
cannot reach an agent that has not dialled in; a long-poll or WebSocket must be kept alive.

**D3. Proxy data through the agent by default.** *For:* engines stay on loopback; one credential
per node; the same path on a desktop and across the internet. *Against:* an extra hop and an
extra process in the byte path; a direct-to-replica mode exists for trusted networks and
Kubernetes. *Note (0.13):* phase 2, with every agent on the gateway's host, routes directly to
each replica's loopback port (section 5.3): an unstarted request is then known for certain, and
a stalled agent never stalls its engines' requests. The proxy comes with remote agents (0.14).
*Note (0.14):* realised for remote sessions (section 5.3), with an unsent marker that keeps
phase 2's certainty about what may be sent again; this host's agents stay direct, byte for
byte.

**D4. Placement stays centralised and optimistic.** *For:* one place sees every device, so
packing, LRU and FIFO fairness keep their 0.8 meaning cluster-wide; the agent's local check makes
stale views safe. *Against:* the coordinator is a single point of decision (not of serving:
running replicas keep serving without it); a standby coordinator is later work.

**D5. Engines do the model math; omnia-infer orchestrates.** *For:* we inherit continuous
batching, paged attention, prefix caching, parallelism and quantisation from vLLM, SGLang and
llama.cpp, and kernels plug into them. *Against:* features arrive when engines ship them, and
engine-specific behaviour (metrics names, KV events) needs adapters.

**D6. Routing as a filter → scorer → picker pipeline of plugins.** *For:* the pattern the Gateway
API Inference Extension and llm-d converged on; new signals are new plugins; profiles per model.
*Against:* weights need tuning, and scores from different signals are hard to compare; mitigated
by `bench` and by logging each decision's scores.

**D7. Approximate before precise cache-aware routing.** *For:* works with every engine, needs no
tokenizer or event stream, and is enough with few replicas. *Against:* misses evictions and
cross-replica sharing; the precise index comes when vLLM/SGLang replicas exist in numbers.

*0.17:* the precise variant is built (D25) for vLLM pools; the approximate memory stays the
fallback whenever precise evidence is missing, and for llama.cpp and MLX.

*0.19:* the precise variant no longer costs an engine round trip (D31); the approximate one stays
the fallback, and every non-precise route decides exactly as before (`kv_overlap` abstains).

**D8. Installs stay explicit.** *For:* no surprise multi-gigabyte downloads, predictable disk
use, matches 0.8's model. *Against:* a new node cannot serve a model until someone fetches it;
`auto_fetch` is an opt-in.

**D9. Keep the Omnia contract and the vendored client small.** *For:* the add-on keeps working
across server versions. *Against:* cluster concepts (nodes, profiles) appear only in `/admin`
and in a separate contract package, not in the client Omnia copies.

**D10. A protobuf schema, JSON on the wire.** Every internal protocol (the agent protocol from
0.13, the route table from 0.15, KV events from 0.17) is a protobuf (proto3) schema checked into
`contracts/`, sent as proto3 JSON over HTTP/1.1 on Connect-style unary paths
(`POST /omnia.agent.v1.AgentControl/Register`, with the version in the package and so in the
path). There is no gRPC runtime on the desktop: the Python side keeps its frozen dataclasses and
the tolerant `Codec`, checked against the schema's descriptor set by a stdlib test, and `buf` is a
dev and CI tool only. Binary protobuf or gRPC, on the same schema and the same paths, only if
message rates demand it (hundreds of agents, or load updates above 100 Hz), and only off the
desktop. Never pickle or msgpack. The engine boundary is not one of these protocols: it stays
the engines' OpenAI-compatible HTTP and Prometheus text, external standards, with omnia-infer's
own extras (worker routes, gauge formats) pinned by an OpenAPI fragment and vectors.
*For:* the IDL every mixed-language serving seam already uses
(TGI, TEI, LocalAI, SMG, vLLM's Rust router, LMCache, Ray, Triton), so a Go or Rust peer gets
generated types; `buf breaking` with its JSON wire rules catches a breaking change; on the wire it
is still JSON: no native dependency, curl-debuggable, works on Windows; the codec's rules (unknown
fields ignored, a missing field means the default) already match proto3. *Against:* the
dataclasses must mirror the schema by hand (the test catches drift); proto3 JSON constrains the
messages (no 64-bit integers, which it writes as strings; every default the zero value; unions as
`oneof`); and JSON costs more bytes and parsing per message than binary, irrelevant at tens of
agents. *Note (0.15):* `ProtoJson`, the one writer of every such protocol, lives in `core/contracts/wire.py`,
so the pure routing package (L1) writes `routing.v1` with it. *Note (0.18):* `omnia.gateway.v1`
is the first stream (D30): the same proto3 JSON, framed as Connect envelopes on one loopback TCP
connection per worker rather than unary HTTP paths, because an admit per request is the one
message rate here that unary calls would make costly.

**D11. The gateway counts load itself.** *For:* at dispatch time the gateway knows exactly what
it has sent and not yet seen finish (requests, and prompt tokens not yet prefilled), while engine
gauges arrive late and lag behind a burst. *Against:* several gateways must share their counts
(through the coordinator) or accept approximate ones; engine gauges remain as a second signal.
*0.18:* the counts are not shared but kept once: gateway workers ask the supervisor for every
admission (D29), so the counts the router reads are as exact with N workers as with one.

**D12. Agents normalise; snapshots resync.** *For:* one vocabulary for every engine's metrics
and KV events; a restarted coordinator or gateway rebuilds its state from one snapshot per agent
plus deltas, with no sequence numbers and no durable store on the hot path. *Against:* the agent
must know each engine's formats (one adapter per engine, which the `Engine` registry already is).

**D13. Sleep before unload.** *For:* a sleeping replica gives its memory back in seconds and
wakes far faster than a cold start, which suits a desktop where a learner flips between a few
models. *Against:* only some engines support it, and a sleeping replica still holds host RAM;
placement must count it.

**D14. Layered, immutable launch profiles with a visible result.** *For:* the engine base, the
model-and-device profile and the local override each have one owner; a released profile never
changes in place; `/admin` shows the merged argv. *Against:* more files than a single options
table; mitigated by keeping the base layer in code (today's `Engine` classes).

**D15. Tokenisation stays in the engines for now.** *For:* the gateway stays engine-agnostic and
light, and every engine already serves the OpenAI API. *Against:* precise prefix routing needs
the prompt's tokens; until it does, the router hashes text blocks (approximate) or uses KV events
(precise, from the engine's own tokens). See open question 11.

*0.17:* still in the engines (D26): the router asks the engine's own `/tokenize`, which also
renders the chat template; the gateway carries no tokenizer.

*0.19:* superseded by D31 for routing: the routing process tokenises with the model's own
tokenizer and template (the `[kv]` extra); the engines still render for generation (Q11).

**D16. Every seam is a schema plus conformance vectors.** A seam between components is the data
that crosses a process boundary, described by a schema in `contracts/` (D10) and proven by
conformance vectors any language can replay: canonical encodings, inputs a reader must tolerate
or reject, and scripted exchanges. A swap test runs any executable against them
(`omnia-infer conformance agent --exec "<argv>"`, and the same for the coordinator, gateway and
engine sides), and the Python implementation must pass its own suite first. A Python object API
alone is never a seam. *For:* a component's language becomes a private choice, proven rather than
promised (the 1.0 exit criterion is a minimal Go agent passing the agent suite); vectors catch
drift between two implementations that live in different repositories, which no surveyed system
guards for its internal IPC; the same vectors serve as regression tests for the Python side.
*Against:* about 400 lines of schema and vectors and a CI job before the first agent runs out of
process; each seam's vectors must be kept current with the code, which golden files regenerated
on request (and reviewed in the diff) make cheap. *1.0:* met (D38): a Go agent passes the agent
suite in CI, and conformance is the compatibility contract; the swap tests are test modules
driven by `OMNIA_INFER_*_COMMAND`, not an `omnia-infer conformance` command.

**D17. Per-replica waiting rooms; the router passes over a full one (0.13.1).** A request is
refused only when the model's total capacity is full. The route is synchronous and admission
counts the request into the chosen room before the event loop runs anything else, so the room
the router saw with space is the room the request enters: no re-pick loop is needed. *For:* one
small rule in the router (`Candidate.queue_full`, applied before the configurable filters, so
no profile can drop it), nothing new in front of the router, a single replica untouched, and
the saturation detector's meaning kept. *Against:* the FIFO order is per replica, not per
model: a request may wait on one replica behind more requests than one sent later to another.
A shared per-model waiting room in front of the router (late binding: a request is routed only
when a slot frees anywhere) would give one model-wide order and route on fresher state, and is
the shape the fair, per-tenant flow control of section 6.2 needs; it moves admission ahead of
routing and changes what the saturation detector counts, so it waits for that work.

*0.16:* fairness is applied inside each replica's room (D23) and a room is full for a request
only when the request may take no place in it (`full_for`), so this decision keeps its form;
late binding is still 0.18's.

*0.18:* late binding was not built: it would change what the saturation detector counts and so
break `workers = 1`'s byte identity with 0.17. With gateway workers the rooms stay per replica
and live once, in the supervisor (D29); late binding is its own decision for 0.19 or later.

**D18. Node identity and transport (0.14).** A node is known by a node token whose name is the
node, from a store apart from the clients' (`token issue --node`; rotation keeps the old token
for a grace period, revocation ends it at the next call), and both channels run over TLS checked
against the operator's CA: the agent dials the gateway's `[nodes]` listener, the gateway reaches
the agent's proxy with a data token new at every epoch. Plain HTTP only between loopback
addresses (tests). A cluster is homogeneous in 0.14: one OS and accelerator family and one minor
version, as launches are built from the gateway's environment and made host-neutral only by
path (`${OMNIA_HOME}`, `${OMNIA_MODELS}`). *For:* a token per node is revocable alone and opens
nothing else; a bearer over verified TLS needs one certificate per host, made with `openssl`
(the package generates none: that would need a compiled wheel); engines never leave loopback.
*Against:* certificates are the operator's to make and renew, and a wrong one shows as a node
`unreachable`; mixed clusters, mTLS and a NAT-traversing data tunnel are later work.

**D19. `max_gpus` is a cluster-wide cap (0.14).** `[devices] max_gpus` caps the GPUs the server
holds on every node together: one `Placement` per slice sees every node's devices, and packing,
LRU unloading and draining keep their meaning across them. A node limits itself with its agent's
`--device`. *For:* no code change, and one server's meaning (`max_gpus = 1` on a shared box)
stays exactly what it was; *Against:* no per-node budget; a model that only some nodes hold can
find the cap taken by models on others: an idle one gives its place up, a busy one makes it
`engine_busy` until it is idle.

**D20. The route table (0.15).** The coordinator publishes every model's replicas, routing
profile and admission limits as one table (`omnia.routing.v1`), and the gateway reads routes
only through a `RouteTableSource` (L1). In process the rows are built live from the pools at
each read, so the table is never stale; out of process it is a state-of-the-world snapshot by
long-poll (`Watch`), never deltas, versioned within a random epoch per coordinator run, with a
stated staleness bound (a 0.5 s tick, one heartbeat, a round trip). A reader keeps its last
table while it cannot connect, adopts a new epoch whatever its version, and falls back to the
default profile when a profile names a plugin it does not know (the coordinator still stops at
start on a bad `[routing]`, as since 0.12). *For:* the gateway can leave the coordinator's
process (0.18) and be written in another language without parsing `config.toml`; a whole
snapshot needs no ordering or resync logic; the rows carry only what a choice reads.
*Against:* the table is rebuilt per request in process (one small allocation per replica,
measured in section 6.13) and, while gauges move, its version grows about once per heartbeat;
`ReplicaPool` stays on both sides until admission moves (0.18). *0.16:* `AdmissionLimits` gains
`fair_queuing` (additive), so a gateway in another process learns whether a pool's rooms are
fair without reading `config.toml`. *0.18:* gateway workers are the table's first readers in
production (`WatchedRouteTable`); they use it to resolve a model and to reach and tokenise on a
replica (`RouteReplica` gains `kv_block_tokens` and `tokenize_path`, additive), never to choose:
the choice stays the supervisor's (D29). *0.19:* `RouteProfile` gains `overlap_credit` (field 6,
additive; the default written as 0, so a default profile reads on the wire as before).

**D21. Routing decisions are a contract (0.15).** A request reads as the canonical prompt text
(Python's `json.dumps(sort_keys=True)` for tools and non-text parts: ASCII only, `", "` and
`": "`, Python's float repr; WTF-8 for lone surrogates; a 1 MiB cap; a `{` within the first 256
bytes), hashed in chained 512-character chunks; weighted totals are IEEE-754 doubles summed in
the profile's order; ties go to the first replica in table order, and a reason's margin tie to
the scorer written first. `contracts/conformance/routing/v1/` pins each rule with request and
decision vectors, replayed bit for bit. *For:* any reader, in any process or language, chooses
exactly as the gateway does, and a change of behaviour shows in a vector's diff. *Against:* the
canonical text is Python-shaped, a known tax on a native router (it must reproduce `json.dumps`
and Python's float repr). *0.16:* the routing decisions are unchanged byte for byte; the
oracle test passes with no flow, and a fair room's answer reaches the router only as
`queue_full`, an input the vectors already carry.

*0.17:* with no live KV stream and no engine KV gauge every decision is 0.16's (the oracle
test, every earlier vector); `kv_room.jsonl` and `kv_prefix.jsonl` pin the precise mode, a
request's `blocks` and a step's engine state (`kv`).

*0.19:* every earlier vector replays unchanged; `kv_overlap.jsonl` pins D34's cost and its
abstaining, and `kv_partial.jsonl` a partial keying (a request's `prompt_tokens` beyond its
`blocks`, read through `total_blocks`). A profile's `overlap_credit` travels in the table.

**D22. Tenants are token groups (0.16).** A tenant is a token's `tenant` field, else its name:
every token is its own tenant unless the operator groups some. Terms live in `[tenants]` (every
tenant's defaults) and `[tenants."<name>"]` (one tenant's own keys, laid over them key by key,
like `[routing]`); the table being there at `serve`'s start turns tenancy on, and without it
every request takes 0.15's path (the FIFO rooms, no gate, no new metric, the same access line
and error bodies). Scopes are permissions named by one table (section 6.10); `use` and `admin`
expand to exactly their 0.15 rights. *For:* §7's per-token quotas and §6.10's tenants in one
model, with no migration of `tokens.json` (an entry without `tenant` is its own tenant) and no
change for a server that does not opt in. *Against:* a tenant's name is a metric label and is
visible to any token with `models.read`; `PUT` rewrites the `[tenants]` tables without their
comments; hand edits need a restart.

**D23. Fair admission per room (0.16).** Each replica's waiting room orders requests by
start-time fair queuing over tenants, one unit of cost per request, with strict priority across
`high`, `normal` and `low`; a newcomer to a full room displaces a lower class's youngest place,
or, under its weighted share of the room, the youngest place of the tenant most over its own,
which is answered `429 queue_full`, `reason: "fair_share"`; under tenancy a stream holds its
slot to its last chunk, so the engine never queues streams the room did not admit. *For:* the
noisy-neighbour bound
§7 asks for (one noisy token cannot push another's p99 TTFT past its SLO, proven on fake
engines and measured live), D17 and the router untouched, and a single tenant served exactly as
before. *Against:* fairness is per room, not per model, so a noisy tenant can still fill other
replicas' rooms; the saturation detector is tenant-blind (`serve` warns when it enforces);
`low` can wait as long as `high` stays backlogged (quotas on `high` bound it); a request is one
unit whatever its length (cost-weighted shares are an open question, section 10); and with no
preemption a newcomer still waits for a running request to end, so on an engine whose streams
last seconds a quiet tenant's TTFT is bounded by one stream's length, not by its solo TTFT
(measured: 0.94 s p99 against 5.0 s without fairness; an engine-level priority or preemption
would be the next step).

*0.17:* a request is tokenised after the quota gate admits it and before it takes a place in
a room; the KV index is tenant-blind.

*0.18:* with gateway workers the rooms are the supervisor's, so fairness, priority and
displacement hold across every worker's requests (a quiet tenant on one worker against a noisy
one on another is the cluster test's case).

**D24. Quotas are leases from the coordinator (0.16).** A `QuotaLedger` holds each tenant's
buckets (requests and tokens a minute), its daily allowance (tokens a UTC day) and the
concurrency slots each gateway holds; gateways lease allowances (`omnia.quota.v1` `Lease`) and
never admit beyond what they hold, so N gateways never over-admit (an unused lease only
under-admits). Tokens are charged after the reply, so the overshoot is bounded by a tenant's
requests in flight. In process the lease is exact and synchronous; a remote gateway leases in
chunks, flushes every second and loses what it holds after a ttl. Usage is booked per tenant
per UTC day in `state/usage.json`. *For:* one quota whatever the number of gateways, built
before 0.18 needs it, with a swap test of two gateway processes; a ledger restart only
under-admits. *Against:* until 0.18 the HTTP lease client is a test fake; a remote gateway's
chunks make the bound per minute, not per instant; estimated usage (engines that report none in
streams) makes token quotas approximate there.

*0.18:* each gateway worker's `QuotaGate` leases from the supervisor's ledger over HTTP
(`LeasedQuotaSource`), the remote mode's first production use. It sends one ledger call at a
time and takes what it reports as spent before the call goes (restoring it if the call fails):
before, two concurrent calls could report the same spending twice, or read a slot count the
other had already changed, and a 2-slot concurrency limit admitted 6.

**D25. Precise prefix from engine events, keyed by the agent (0.17).** Each agent subscribes to
its replicas' KV events (ZMTP on the standard library), keys every stored block with omnia's own
chained hash over its token ids, and relays only the keys (`omnia.kv.v1`); the coordinator
applies them to each pool's index. A pool routes precisely only when every candidate's stream
is live at the request's block size; otherwise exactly as 0.12 did. *For:* the gateway learns
what the engine evicted (D7's "against"), never reproduces an engine's hashes (they change with
its version and its seed), and any engine whose events carry token ids fits behind one more
batch reader; speculative entries keep a burst on one replica before its events arrive.
*Against:* a stream per replica and an index per pool to keep bounded (FIFO caps, section
6.13's trigger); events lag by up to a flush (100 ms); blocks whose content is not their token
ids alone (multimodal, cache salts, LoRA) are keyed apart or dropped; a shadow radix tree alone
was rejected (it cannot see evictions other traffic causes), so was a pyzmq relay process per
replica (one more supervised process, for about 250 lines of ZMTP).

*0.18:* the index stays one, in the supervisor; a worker sends the keys it computed with its
`Admit`, and the supervisor's pool scores and speculates on them exactly as in one process.

*0.19:* the keys and the index are unchanged; a request's keys may now be *partial* (D33): an
exact leading prefix of its blocks, its prompt's tokens estimated, never a wrong key.

**D26. The engine tokenises for the router (0.17).** Before routing, the pool asks one
replica's `/tokenize` for the prompt's tokens, rendered by the engine's own template, only for
a prompt with a full 512-character chunk and within 100 ms; anything else stays approximate.
*For:* no tokenizer, template or compiled wheel in the gateway (D15, the desktop rule), and the
tokens are exactly the engine's (the live check found every predicted key stored, and the
predicted cached tokens equal to the reported ones). *Against:* one more request to an engine
per routed request, measured against section 6.13's trigger; the next step if it is met is HF
`tokenizers` in a process pool.

*0.19:* the trigger was met (0.17's 21 ms a call); the engine's `/tokenize` is now the fallback
of D31's local tokenizer (a request the lanes cannot render, files not on this machine, or the
`[kv]` extra not installed), and its shadow check's reference.

**D27. Gateway shapes; request state is composed, not inherited (0.18).** The data plane has
one interface, `Gateway`, with two shapes chosen once by `ServerRunner`: `SingleProcessGateway`
(`[gateway] workers = 1`, the default; 0.17's process, its answers byte for byte 0.17's) and
`MultiProcessGateway` (a supervisor and N `omnia-infer gateway` workers). What a request needs
(resolving a model, admission, quotas, the route table) reaches the request path as interfaces
(`Models`, `Admission`, `QuotaSource`, `RouteTableSource`), each with an in-process and
a remote implementation, so the pipeline and the routes are the same code in both
shapes. *For:* the desktop and every single-process deployment are untouched (a recorded
session replayed as a golden proves it); a worker is a composition, not a subclass, so neither
shape carries the other's state; a worker in another language replaces exactly one process
(`OMNIA_INFER_GATEWAY_COMMAND`, `PROCESS.md`). *Against:* two compositions to keep in step (the
transcript and cluster tests replay the same session through both); a worker is one more
supervised process with its own restart and fencing.

**D28. One listening socket, bound once and shared, on every OS (0.18).** The supervisor binds
and listens on the public address once; each worker accepts on that same socket (POSIX: the
descriptor inherited through `pass_fds`, named by `--listen-fd`; Windows: `socket.share(pid)`,
sent in the worker's `Welcome`). *For:* no `SO_REUSEPORT` (Windows has none, and it rebinds per
process); a worker restart never closes the port; the kernel spreads connections with no proxy
hop. *Against:* the spread is per connection, not per request: a client that keeps one
keep-alive connection stays on one worker, so a few heavy clients can leave the workers uneven
(`omnia_infer_gateway_worker_requests_total{process}` shows it; `reuseport` is the trigger if
it matters). *1.0:* amended by D36: on Windows only the first worker that accepts holds the socket
(asyncio's proactor), and any worker's exit rebinds it.

**D29. Admission and the choice stay central (0.18).** A worker sends `Admit` before every
send; the supervisor's `AdmissionBroker` runs the one-process path (`ModelManager.admit` →
`ReplicaPool.admit`: resolve, ensure, route, the fair rooms, the saturation detector, the KV
index) and answers a ticket and the replica's address, or the refusal one process raises; the
worker sends to the engine itself and releases the ticket with the outcome (D3: the bytes never
pass through the supervisor). *For:* every decision is the one a single process makes for the
same arrivals (a 500-case property test against the one-process oracle), so fairness, quotas,
displacement and the KV index need no merging and no approximate counts (D11's "against" is
gone); the router and the rooms keep one copy. *Against:* an admit's round trip per request
(`omnia_infer_gateway_admit_seconds`; section 6.13), and the supervisor's CPU per request
bounds the whole: the measured ceiling and the trigger for a credit fast path (workers admitting
locally from leased slots) are in section 6.13 and Q14.

*0.19:* a worker no longer tokenises: where a row's replicas stream KV events, its `Admit` carries
the request itself (`prompt`, a `PromptInput`: path and body), and the supervisor keys it with
the same `ReplicaPool.keyed` one process runs, so both shapes share one decision path and a
node-proxied replica routes precisely too. A worker that sends `digest.blocks` is still believed.

**D30. `omnia.gateway.v1` is a stream (0.18).** One loopback TCP connection per worker carries
every message both ways as Connect envelopes (a flag byte, a 4-byte big-endian length, at most
4 MiB, then the proto3 JSON of one `Frame` whose `oneof` is the message): `Hello`/`Welcome`
(the run's secret, the protocol version, the shared socket on Windows), `Admit`/`Admitted`/
`Refused`, `Release`, `StreamEnded`, `Cancel`, `Resolve`, `Ensure`, `Ping`/`Pong` (1 s; a worker
silent for 5 s is fenced), `MetricsPull`/`MetricsSnapshot`, `Drain`, `Ready` and `Bye`. Calls are
matched by id and answered in any order. The route table and quota leases stay on their unary
HTTP paths (low rate). *For:* one connection, no per-call HTTP cost, and the same schema rules
as D10 (descriptor in `contracts/`, conformance vectors, a swap test of a scripted worker);
JSON keeps it debuggable. *Against:* a stream needs its own framing, ordering and lifecycle
(`PROCESS.md` pins them); binary frames are left for when the measured cost calls for them
(Q14).

*0.19:* the per-request frames (`Admit`, `Admitted`, `Release`, `StreamEnded`) are written and
read by hand (`HotFrames`), byte for byte the JSON `ProtoJson` writes (golden files and a property
test hold them equal); anything else, or any other form of them, goes through `ProtoJson`. The
wire is unchanged; `Admit` gains field 8, `prompt`.

**D31. The routing process tokenises, in lanes of its own (0.19).** The process that routes (the
gateway in one process, the supervisor with workers) tokenises a prompt itself, with the model's
own tokenizer (HF `tokenizers`) and chat template, in *lanes*: `spawn` processes that dial it
back on loopback and answer jobs in order over that one connection (length-prefixed pickles), as
llm-d's tokenizer pool does beside its scheduler. The request is still forwarded as text; the
engine's `/tokenize` is the fallback (D26). A request goes to the lane its first prompt chunk
names, so prompts sharing a start meet one PrefixStore (D33); a lane holds at most 8 jobs and a
request waits at most 100 ms (else the route is approximate: `local_busy`, `local_timeout`,
`local_error`); a lane whose process dies starts again after 1 s, doubling to 30 s. The files are
found on this machine (a weights directory, else the Hugging Face cache's `refs/main` of the repo
id), fingerprinted by path, size and mtime, and not used when the launch overrides the tokenizer,
template or revision, or `[engines.vllm] local_tokenizer = false`. *For:* no engine round trip
before a routed request (0.17's 21 ms), node-proxied replicas route precisely, and rendering, the
one CPU-bound Python step, runs in processes of its own (§6.13 rule 3, C1's one exception), never
on the loop and never in a thread. *Against:* compiled wheels, so an extra for servers (`[kv]`),
never on a desktop; up to 4 lane processes of about 50 MB each; and a renderer that must match
vLLM's (D32). *Rejected:* a thread (`run_in_executor`): rendering holds the GIL against the
routing loop, which is the measured bottleneck (Q14); and a `ProcessPoolExecutor`: its queue and
management thread added 0.1–0.3 ms a call on a busy loop, against a socket's two writes.

**D32. Local rendering, verified rather than trusted (0.19).** `ChatTemplate` renders the
request's `/tokenize` body as vLLM 0.16 does through transformers 4.57: the template file or the
config's `chat_template` (`default`, or `tool_use` with tools), transformers' sandboxed
environment and filters, the special tokens as variables, the request's `chat_template_kwargs`
over them (`None` and `"auto"` left out), vLLM's content-format detection, its tool dump and
`continue_final_message`'s cut. What it cannot reproduce exactly (a request's own template,
content parts, message fields vLLM rewrites, keyword arguments transformers consumes) goes to
the engine. Three checks: template vectors recorded with vLLM's own code (CI, every leg),
tokenizer vectors recorded live (replayed where the files are), and a run-time shadow check: the
first 32 local results per model, then one in 1024, are compared off the request's path with the
engine's own `/tokenize`; one difference turns local tokenising off for the model (the engine's
path takes over, 0.18's behaviour) and is counted (`local_mismatch`). *Rejected:* `transformers`
in the extra (exact by construction, but about five compiled dependencies).

**D33. The PrefixStore: exact segments, partial keys (0.19).** Each lane caches the tokens of the
prompt segments it encoded, a segment ending right after a special token (`<|im_end|>` …), where
HF `tokenizers` itself splits its input, so cached and fresh tokens join exactly; segments chain
over the text before them (`blake2b-64(parent ‖ fingerprint ‖ text)`), bounded at 2²² tokens and
2¹⁶ segments a lane (LRU). A rest longer than 4096 characters is not encoded on the request's
path: the answer is *partial*, the keys of the cached prefix's full blocks and an estimated token
count (`RouteRequest.total_blocks`), and a background job encodes and stores the rest. The first
16 splices of each tokenizer are compared with a whole encode; one difference (Metaspace with
`prepend_scheme = "first"`) turns splicing off for it. *For:* llm-d's asynchronous tokenisation
with D25's exact chain (llm-d's character chunks could shift a token at a chunk edge, which
would break every later key). *Against:* a prompt with no special token past what is cached is
encoded whole.

**D34. `kv_overlap`: Dynamo's KV-aware cost (0.19).** For a precise route, each candidate costs
`load + overlap_credit · (1 − held / total)` (its gateway-counted load, plus the share of the
prompt it would prefill), scored min-max with the lowest cost first; it abstains (its weight left
out) whenever the route is not precise. `[routing] overlap_credit` is in (0, 1], 1 by default
(a full hit worth one request of load), and travels in `routing.v1` (`RouteProfile` field 6, 0
read as 1). It weighs 0 unless a profile names it: in the live ablation, weight 2 cut W2's TTFT
p50 by 23% against the default profile, with a higher hit rate, but raised W1b′'s by 16% with a
lower one (section 6.13), short of the rule that a default must win the cache-pressure run. *For:* Dynamo's `w · prefill blocks + active blocks` with requests alike, with no
hidden state, so its decisions replay as vectors. *Against:* load is counted in requests, not
tokens.

**D35. Whisper on Apple silicon runs on MLX (0.20).** faster-whisper's GPU build is CUDA only, so
a Mac's speech model ran on its processor even in GPU mode. Every Whisper id now has a second
catalog variant, `mlx_whisper` (GPU mode, macOS/arm64/metal), after its faster-whisper one: the
`BackendResolver` skips faster-whisper's missing Mac GPU build and lands on it, while CUDA and
every CPU keep faster-whisper; the ids, `/v1` and the client do not change (Omnia's ADR-076 D6).
The engine is pip-locked (mlx, mlx-whisper, PyAV, numba on Python 3.13; torch left out, as only
mlx-whisper's weight converter imports it) and runs inside the same stdlib speech worker, which
gained `--engine`: a `Recogniser` collaborator does load, decode and recognise, and a
conformance test holds both backends to one reply, key for key. Its weights are mlx-community's
conversions, pinned by commit, size and sha256, written under `mlx/` in the model's folder
(faster-whisper's files hold a `config.json` too). The sizes are capped so speech fits beside a
4B chat model on a 16 GB Mac, within Metal's default working set there: fp16 up to
large-v3-turbo, large-v3 as 8-bit only (fp16 would need over 4 GB), no 4-bit (Whisper's decoder
loses words). Each variant declares the worker's measured peak footprint on an M4 times 1.15:
medium 3100 MiB, turbo 2900, large-v3 3300 (the planned 2800 cap was an estimate; the process
around MLX's own 2.1-2.3 GiB peak adds Python, numba and PyAV). On that M4 a 3.4 s answer took
1.9 s with medium against 7.3 s on the processor, and a 28.6 s clip 3.4 s against 18.8 s, with
the language detected and word timestamps on (each a further encoder pass in mlx-whisper; a
known language and no words bring a short answer to 0.8 s). *For:* the closest reuse of the MLX the Mac already runs, the same worker,
logs and lifecycle, and openai-whisper's own transcript fields, so no adapter loses any.
*Against:* greedy decoding and no voice-activity detection (no beam search, Silero VAD), so the
words may differ from faster-whisper's: `condition_on_previous_text` is off and a silence that
looks hallucinated is skipped. whisper.cpp was rejected: its releases ship no macOS server
binary (we would build and publish one), its server decodes WAV only and its JSON lacks the
reply's confidence and duration; revisit it if speech on Vulkan GPUs becomes a goal, where one
ggml engine would cover both.

**D36. Gateway workers are recycled one at a time; on Windows any exit rebinds the socket (1.0;
amends D28).** `GatewayWorkers.recycle()` replaces each slot in turn: the replacement starts
under the slot's other id (`gw-i`/`gw-(i+N)`), and the old worker is sent `Drain` only once the
new one says `Ready` (60 s, else the recycle stops and the old one stays); `POST
/admin/gateway/recycle` starts it. A draining worker stops accepting first and waits up to 5 s
for every connection it accepted to send its request, so uvicorn's shutdown closes none that a
client was about to use: a recycle under 64 clients failed none. On Windows, 0.18's "a killed
worker breaks the shared socket" is asyncio's proactor loop tying the socket to the completion
port of the first worker that accepts: only that worker accepts (the others' first accept fails,
`WinError 87`, reproduced on a Windows machine on 0.20.0 too), and once it died no process
could. So there any worker's exit drains every worker, binds the same address again
(`SharedListener.renew`: every 50 ms for 30 s while the old copies close) and starts N workers on
it, and a recycle is that rebind; a worker never exits for the expected accept failure (the plan's
"exit 4 on a lost listener" made every new worker but the first exit and rebind again, in a loop,
on CI). One owner renews the socket at a time (`_request_rebind`), a replacement whose id an older
worker still drains under waits for it, a worker that never became ready backs off, a launch that
fails is retried, and an address lost for 30 s drains and exits 3. POSIX keeps one restart per
exit (exit 4 too). A worker's counters outlive it (a last unasked `MetricsSnapshot` before `Bye`,
call 0; `RetiredSums`). *For:* the recycle code every leg tests carries the Windows recovery; no
uvicorn internals beyond reading whether a connection has begun a request; no supervisor CPU per
connection; no new `gateway.v1` frame. *Against:* on Windows one worker serves (the others stand
by), and one exit or a recycle replaces every worker, resetting the old socket's backlog (those
clients see a connection reset) while new connections wait for the new workers (about 1-2 s).
asyncio's selector loop would let every Windows worker accept; tried, it left workers' loops
stalled for 10 s and more on CI's two-core Windows runner, for a cause not found, so it is not
shipped (Q17).

**D37. An agent told to stop drains (1.0).** `Snapshot.draining` (agent.v1 field 5) and
`ROUTE_STATE_DRAINING` (routing.v1, 3), both additive. An agent with `--drain-seconds` above 0
(120 by default; `serve`'s own agents 0, so a server's shutdown is unchanged) keeps its session
when told to stop, says it drains, and refuses places; the coordinator places nothing on its
devices; each pool retires its replicas there (`ReplicaPool.retire`: never chosen, one more started
on a free GPU elsewhere, never by unloading anything, each unloaded at load 0), and the agent
exits once it runs nothing, at its deadline (then unloading what is left), or cut off for a lease.
A coordinator restarted meanwhile hears `draining` in the registration, so the node stays
drained. *For:* an upgrade is restarting each node's service in turn, with no admin call and no
failed request while another GPU has room; the deadline bounds a drain that cannot finish.
*Against:* where no other GPU has room, requests for its models wait for a start
(`load_wait_seconds`) instead of being served by the draining replica, which is never chosen; a
replica's stand-in starts only once its node drains, so a model's first requests after the drain
began wait for that start.

**D38. The 1.0 compatibility promise (1.0; amends D16).** From 1.0.0 the frozen surfaces are the
HTTP routes, scopes, bodies and error codes; metric names and labels (new families and label
values allowed); the client; the CLI, its flags, exit codes and JSON lines; config keys; public
environment variables; the five v1 contracts (`agent`, `routing`, `kv`, `quota`, `gateway`) with
both `PROCESS.md` files; and their existing vectors. Each changes only additively until 2.0.
Versions follow SemVer: a node must share the coordinator's `major.minor` (patches may differ
either way), a gateway worker its supervisor's exact version. A deprecation is announced in a
minor's `Deprecated` section, warned at use, and removed only in the next major (1.0.0 deprecates
nothing: no pre-1.0 alias or fallback was left to drop; the engine-env re-point stays, as the
migration of omnia-infer's own state). Conformance is the contract: the suites in
`tests/contracts/` and the vectors in `contracts/conformance/` are normative, and any
implementation must pass them (CONTRIBUTING.md lists how to run each against another one).
CI enforces it: `buf breaking` against the base and the newest `v1.*` tag, the descriptor sets
rebuilt and compared, `docs/openapi.json` checked to be a superset of
`contracts/http/v1/openapi.json` (no path, schema or property lost, no type changed, no new
required field, no enum value or error code dropped), and the Go reference agent
(`contracts/reference/go-agent/`, CI only, never shipped) passing the whole agent swap suite.
Not frozen: internal Python, log text, `HELP` text, engine locks, and the on-disk state (migrated
forward, never back). *For:* an operator and a second implementation can rely on what a minor
release does not break, proven rather than promised (D16's exit criterion met). *Against:*
every wire or HTTP change now needs a field it can add, and a mistake in a frozen surface waits
for 2.0.

**D39. One dependency manifest; generated locks and pins; impact-scoped CI (1.1).**
`deploy/deps/manifest.toml` is the one place a pin lives (section 6.7): `[[tool]]`,
`[[python]]`, `[[lock]]`, `[[binary]]`, `[[wheel]]`, `[[artifact]]`, `[[source]]` and
`[[weights]]` rows, read strictly by `bootstrap/commands/tools/deps` (an unknown key, a duplicate id, a bad platform
or sha256, or a reference outside `engine:`/`model:`/`module:`/`test:`/`ci:` is an error), each
saying what uses it. The engine locks are compiled from their rows (`scripts/deps/lock_engines.py`,
each row's `--exclude-newer`, the manifest's `uv`: all 23 reproduce byte for byte, proven by
`deps-locks.yml` with network); the engines' upstream pins, the catalog's weights and the Kokoro
worker's tables are modules rendered from it, deterministically, and checked to equal their
render. `omnia-infer deps check|impact|show|generate` is a repository tool (the installed package
never reads the manifest). A change that touches only the manifest and its generated files runs
the tests its entries reach plus `tests/architecture` and `tests/contracts`; any other change
runs the full suite. The native modules (the Rust crates, the Go programs and the extensions,
`extensions/kernels/` among them) run in one `Native (<os>)` job per OS rather than a job per
module and OS: each declares its toolchain, OSes, commands by stage and the paths that affect it
in a `ci.toml` beside its sources, and `scripts/ci/native` discovers them, runs only the ones the
Test plan marks as affected (all of them when the plan cannot be made), sets up Rust or Go only
when a selected module needs it, and fails the job after every module has run. A new native
module is a descriptor, never a workflow edit; the Go reference agent, a contract check, runs in
the `Contracts` job. Releases read the same descriptors (`release.yml`, one workflow): at
omnia-infer's tag `v<version>` every module's `[release] bundle` commands rebuild its files and
`scripts/build/bundle.py` packs one release kit per platform, `omnia-infer-<version>-<os>-<arch>.zip`
(omnia-infer's own wheel, that platform's `[[artifact]]` and `[[wheel]]` rows that name the kit
in `bundle`, each at its `path`, and a `bundle.json` of their sha256s), refusing a member that is
not its row's; the kits and `SHA256SUMS` are the release's only assets. A `[[bundle]]` row pins a
kit by URL alone: it holds the wheel the pins are generated into, so its own bytes cannot be
known in the source it ships; the runtime (`BundleFetcher`) verifies each member it takes,
extracts only those (stdlib `zipfile`), keeps the kit once per version, and reads the kit or a
member from `OMNIA_INFER_ARTIFACTS_DIR` first, so one zip is an offline host's whole native set
and, with `pip install` of its inner wheel, omnia-infer itself. A module with its own version
releases on its own tag, `<tag>-v<version>` (`kv-keys`), to PyPI only; engines' dependencies and
model weights are never in a kit. Omnia's Mac runtime (the tag's source archive) and the server
deploy (a git checkout) do not use the kit yet; either could install from it later. Weights rows hold a variant's files (one repo and revision, or a URL per
file) rather than one file a row, so the catalog reads `WEIGHTS["<model id>/<format>"]` whole.
*For:* one place to bump; what a bump touches is known before it is made; the regeneration is
proven byte-identical, and the catalog and install plans deep-equal a snapshot taken before the
move. *Against:* one more generated layer to keep in step; uv's output must stay pinned (a new
uv may reformat every lock). *Rejected:* git submodules or a vendored `3rdparty/` tree (the
scope's decision: sources are fetched by URL and sha256 at build time), and a pyproject
workspace with one lock per engine (uv's universal locks would not give the per-platform hashed
requirements files the installer reads).

**D40. Speed is estimated per machine, then measured; a text model's `viable` is computed (1.1).**
Decode at batch 1 is memory-bound and a prompt compute-bound (the roofline model, section 11),
so a text variant's speed here is, before any download:

```
bytes_per_token = weights_bytes x active_fraction + kv_bytes_per_token x 1024
decode_tps      = efficiency x bandwidth / bytes_per_token
offloaded       : decode_tps = 1 / (gpu_bytes / (eff_gpu x bw_gpu) + ram_bytes / (eff_cpu x bw_cpu))
prompt_tps      = 0.5 x fp16_flops / (2 x active_params)
```

1,024 context tokens is the estimate's convention. The bandwidth and FP16 figures are the
vendor's (`HardwareTable`, matched by the device name's words, the row with the most words
winning); a processor on unified memory is its chip, one beside its own RAM a conservative 40
GB/s (below dual-channel DDR4-3200's 51.2), as no probe reads memory speed. `efficiency` is
calibrated for (engine, mode, device), else the backend's prior, derived from llama.cpp's public
scoreboards for Llama 2 7B Q4_0 (3.825 GB, tg128) as `tg x 3.825 / bandwidth`: Apple silicon's
29 rows (discussion 4167) give 0.36-0.84 with a median of 0.70, falling with bandwidth (an M2
0.83, an M4 0.77, an M1 Ultra 0.36-0.40), so `llamacpp:metal` and `mlx:metal` are 0.70; NVIDIA's
(discussion 15013) give an RTX 3060 0.80, an RTX A5000 0.65, an RTX 3090 0.65 and an RTX 4090
0.71, so `llamacpp:cuda` is 0.65; `vllm:cuda` 0.60 (AWQ at batch 1); the CPU, ROCm and Vulkan
are llmfit's default (0.55) or below it. The prompt's 0.5 is the same scoreboards' pp512 over
the cards' dense FP16 figures (0.49-0.57). Calibration records `measured / roofline at
efficiency 1` after a prepare (and after a fetch while none exists), loading the smallest
installed model of the engine through placement, never while the device computes for anyone,
in at most 30 s; its job never fails for it. A text variant with a cost is viable when it fits
and its estimate is at least `VIABLE_TOKENS_PER_SECOND = 5`. *For:* Gemma 4 26B-A4B (about 2.6
GB read a token as a mixture of experts) is offered on a CPU fast enough for it, and a dense 14B
model on a slow one is refused with its speed named; the listing says how fast a model will be
before a download; one measurement corrects every model on that engine. *Against:* other kinds
(speech, voices, images, embeddings) keep their static priors; the estimate judges this host
only (a cluster's per-node speeds are Q18); one efficiency per device cannot follow the per-token
overhead that makes Apple's largest chips slower than their bandwidth says (an M1 Ultra's
estimate before calibration is nearly twice its measured rate), which calibration corrects.
*Rejected:* a fixed per-token overhead term (it fits Apple's table better, but needs a second
constant per backend and per layer count, with no data for most engines yet), and measuring
every model at install (a load per model, where one per engine suffices).

**D41. Kernels are an op library beside the extensions; extensions are packages installed into
an engine's venv; activation is per model; no `.patch` files (1.1).** `extensions/kernels/`
holds the ops (registry and dispatcher, one folder per op with its spec, reference, implementations, tests and benchmark);
`extensions/<engine>/` hold what plugs them into one engine, through §6.12's extension points in
order: its registration APIs and entry points (vLLM's `general_plugins`, `CustomOp`), then one
version-guarded patch applied at load (mlx-lm's loader), never a source patch. Each op's
implementations subclass that op's abstract base (a `KernelImpl`), and each plug point is an
`Extension` whose `apply(ctx, additional_config)` reads only its own table of the model's
options. Both are real code
built into reproducible pure-Python wheels that are pinned by URL, size and sha256 in the
manifest (D39) and installed after the engine's lock, gated by platform (the mlx ones on
`macos-arm64-metal`, the vLLM skeleton never yet). A kernel is an optimisation for particular models' ops,
never a global switch: a catalog variant lists its ops in `extensions` and names the
optimisations it uses, with their options, in `additional_config` (in the spirit of vLLM's
`--additional-config`); each optimisation, an op's binding or a model family's wiring,
registers itself into its engine's registry, so one serves every model that names it, each with
its own options, a model may combine several, and adding one is a new subpackage, never an edit
to a central list; nothing else turns one on (no environment variable). A table for an op the model does not list, an
unknown key, or an implementation nobody declares is warned about and ignored, and an op,
implementation or platform that cannot run leaves the engine's stock path. *For:* the extension points §6.12 names; an engine's stock path
always one guard away, without a fork; the choice and every rejection visible in the log and the
argv. *Against:* mlx-lm internals are wrapped behind a version guard and must be re-tested on
every lock bump (`deps check` fails until the row's `tested_with` agrees with the lock); Metal
tests do not run on every CI host; a custom Metal kernel costs more CPU per call than MLX's own
ops. *Rejected:* source patches and `.patch` files (the scope's decision), a submodule or a
vendored tree, a `sitecustomize` or `.pth` hook (invisible in the argv, against D14), and a
process-wide switch (`OMNIA_INFER_KERNELS`, `OMNIA_KERNELS_<OP>`): it would apply one model's
optimisation to every model the engine serves.

*1.8 (D54):* the wheels are gone, and with them their rows, checksums and reproducible build: the op
library and the extensions are one package, `extensions/omnia_ext/`, that travels with omnia-infer's own
worker code; an extension's versions are in its `extension.toml`. The rest stands. The vLLM skeleton,
which registered nothing, is gone too; its next user starts from the frame.

**D42. vllm-metal is a Mac engine behind the catalog order, placed by measurement (1.1).**
`vllm_metal` starts the server `vllm` does (`VllmServerEngine`), without what only CUDA has (KV
events, a CPU tier of the KV cache, offloaded weights, an fp8 cache), pinned by one lock: vLLM's own macOS wheel and vllm-metal's,
by URL and hash at the tag vllm-metal pairs them at, with mlx-lm 0.32.2 from PyPI overriding the
git commit vllm-metal names (no hash pins a VCS install; the 12 commits between touch no Qwen3
code) and without its torch nightlies (they leave their index; the text path runs on MLX). Its
wheels need macOS 15: an older Mac gets `unsupported_host` (`MacOsAtLeast`), and the order falls
through. It runs MLX's own 4-bit files, so its variant shares the MLX variant's download. On a
Mac every model shares one pool of memory, so its KV cache is sized (`kv_cache_gib`, the
variant's 1.5 GiB, or one whole window when an operator's `ctx_size` asks for more:
`kv_bytes_per_token` from the catalog) rather than a share of Metal's working set. A window is
counted as vLLM counts it (1.1.1): whole 16-token blocks, plus the null block its pool holds
back, plus 2%; 1.1.0 passed exactly `kv_bytes_per_token x --max-model-len`, and vLLM refused a
32768-token window by one block. The memory placement asks for is the catalog's `fit` less its
own cache plus that one, so placement and the launch agree; where that is beyond the machine's
budget (half of a Mac's memory), the engine serves the longest window that fits
(`TextEngine.fitted`) and `context_tokens` reports it, rather than start a server that cannot. Its
start probe is off (it refused one start in three when other programs paged memory meanwhile). It
batches continuously up to 16 requests unless `parallel` says otherwise. The rule, applied to
§6.5's table: the one-stream winner is the first Mac GPU variant (Omnia's desktop serves one
learner), and vllm-metal won it in two rounds of three, 1.11x MLX and 1.52x llama.cpp at the
median; it also met the many-user rule (total at 8 streams at least 1.3x the best other engine,
TTFT p99 at most 1.5x: 2.88x and 0.05x llama.cpp's). The fallback after it is llama.cpp, not
MLX although MLX decodes one stream faster: llama.cpp also serves the CPU mode, its slots bound
its memory, and it takes `[context]` settings; MLX batches without a bound (10-11 GB at 8-16
streams, half of 16 streams failed) and takes none, so it stays last, chosen with `[backends]`.
`viable` needs no change: every engine is well above 5 tokens a second here (D40); vllm-metal's
speed prior is MLX's times its one-stream ratio (0.75). *For:* the fastest single answer a Mac
gives, and three to five times the total for several users, in the engine Linux already runs.
*Against:* 25 s from start to first answer against 5 s (after every idle unload), 520 MB more to
download, about 1.5 GB more memory than MLX at one stream, a young project whose quantisations
and memory behaviour move between tags (one pinned tag; `deps impact vllm_metal` lists its
tests), and no extensions on it in 1.1 (D41). *Rejected:* MLX first (it won no round against
vllm-metal's median, and a `[context]` table would stop it starting); building vLLM from source
in CI (vLLM publishes the macOS wheel); a submodule or a vendored tree.

**Since 1.1.3.** A `[context]` key the selected engine does not use no longer stops `serve`:
`TextEngine.unused_context` names such keys (every key for an engine with no context settings, MLX
among them; a quantised `kv_cache_type` for vllm-metal, whose cache is always f16), `with_context`
drops them before laying the rest over, and `InstalledModels.check_context` logs one warning per
installed model and engine at start, naming the model, the engine and the keys; `GET
/admin/status` carries the same lines in `warnings`. Switching a Mac's GPU text to MLX with
`[backends]` therefore keeps a table written for llama.cpp. A setting invalid in itself (a bad
type or value in the table), or one an engine uses but cannot run (a window beyond training, a
cache type vLLM has no equivalent for), is still a `config` error at start.

**D43. The KV keys and index have a native implementation, with a pure-Python oracle and
fallback (1.1).** `native/rust/kv-keys` is a Rust crate (PyO3, abi3 for CPython 3.10 and up,
built by maturin) shipped as the `omnia-infer-kv` wheel for macOS arm64, Linux x86_64
(manylinux 2.28) and Windows x86_64: `kv.v1`'s chained keys (BLAKE2b with an 8-byte output, from
`blake2b_simd`), the prefix index (the same FIFO bounds, speculation expiring at a `now` the
caller passes, so the Rust side reads no clock) and the agent's engine-hash map. One ABC,
`KvKeys` (`core/kv_keys/`), is the contract: `keys_of`, `packed_of`, `index(bounds)` and
`engine_keyer(model, capacity)`; `PythonKvKeys` is omnia-infer's own code moved there unchanged
(`KeyChain`, `PythonIndex`, `PythonEngineKeyer`), and `RustKvKeys` the wheel. Callers
(`BlockKeys`, `KvBlockIndex`, which keeps the clock and the bounds, and `KvKeyer`) reach one only
through `KvKeysSelector`, which reads `OMNIA_INFER_KV_KEYS` (`envs.py`, at every call; the env
wins over any config): `auto`, the default, takes Rust when the wheel imports, `python` forces
the oracle, and `rust` without a working wheel says so in the log and runs Python. The wheel is
imported once and guarded: a missing or broken one, or a platform without one (an Intel Mac,
Linux or Windows on ARM, a free-threaded interpreter), reads as absent. A lane answers packed keys (8 big-endian bytes
each, read back as `PackedKeys`, a tuple that keeps its bytes for the Rust index); that is
lane traffic, internal and not frozen (D38); the `kv.v1` wire is unchanged. CI's `Native` job
runs every KV test on both implementations on three OSes, among them differential tests over
10,000 random token arrays, 5,000 random sequences of index operations and 2,000 random runs of
engine events. The `[kv]` extra names `omnia-infer-kv==0.1.*`, which `kv-keys-v0.1.0`
published (`release.yml` on its own tag, trusted publishing); the manifest pins each platform's file as a
`[[wheel]]` of ours with `install_into = ["extra:kv"]`, which `deps check` holds to the extra's spec;
a desktop never installs it (D31). Built ahead of §6.13's trigger, by the
maintainer's decision. *For:* a route's KV work at 0.15× and the agent's ingest at 4× 0.17's,
the supervisor 16% cheaper a request with every prompt keyed, the Python oracle kept and every
decision identical. *Against:* a compiled wheel in an optional extra, three platforms built in
CI, a second implementation to keep in step (what the differential tests are for); 0.19's
supervisor bar is still not shown met. *Rejected:* RustCrypto's `blake2` (slower a block here
than `blake2b_simd`), the buffer protocol for token arrays (not in the limited API before 3.11:
an `array('I')` is read through `tobytes()`), and moving `KvFeed`'s parsing into Rust (out of
scope; it parses a batch's keys in one pass instead).

**D44. A Go gateway worker, selected by config, swapped through `PROCESS.md`, versioned with its
supervisor (1.1).** `native/go/gateway-worker` is a second implementation of one gateway worker
process, written from `gateway.proto` and `PROCESS.md` alone in Go's standard library, and it
ships: `[gateway] worker = "go"` (default `"python"`, an additive config key) makes `serve`
start it in place of `omnia-infer gateway`. The supervisor, the channel and every contract are
unchanged; the binary reports the supervisor's exact version, so one is pinned per platform and
release (`[[artifact]] gateway-worker-<version>-<goos>-<goarch>`, built with
`CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags "-buildid=
-X main.Version=<version>"` and the manifest's `[[tool]] go`, the same bytes on any host: CI rebuilds each row and checks its
sha256, and the release refuses to pack a mismatch into the platform's kit, D39). The gateway depends only on
the `GatewayWorker` ABC, and `GatewayWorkerSelector` is the one place that chooses an
implementation (`OMNIA_INFER_GATEWAY_WORKER` over the config key); a native worker that cannot be had (no build for this
platform or version, offline with no artifacts folder, a file that is not the pinned one) falls
back to Python with one warning rather than failing the start. Its request path matches the
Python worker's by the vectors that pin a client's view: the gateway.v1 and routing.v1 `requests/`
vectors (replayed by its own Go tests), the gateway swap, cluster, identity and chaos suites, and
1.1's HTTP transcripts and metrics parity, on Linux, macOS and Windows CI. Where it cannot decide
exactly as the Python worker would (a body FastAPI coerces or refuses; a reply Python re-encodes;
a prompt whose canonical text needs Python's own `repr`), it lets the supervisor answer, or sends
no digest, rather than guess. *For:* one process replaced, proven by suites; on the fake-engine
rig N = 2 serves several times the Python workers' peak, so the supervisor, not the workers,
bounds the whole (section 6.13), and on Windows every worker accepts (Q17). *Against:* two
implementations of the request path to keep in step (the HTTP transcript and metrics parity
vectors are how, and any change to the Python worker's answers is re-recorded and replayed
against both); Windows socket adoption by raw `ws2_32` calls; the relayed routes cost the
supervisor a hop; and the supervisor still bounds the whole (Q14 stays open). *Rejected:* a
native supervisor (the coordinator stays Python, section 6.13), cgo or any third-party Go module
(a static binary on every platform, and nothing to pin but the toolchain), and serving the
re-encoded routes natively (their bodies are FastAPI's serialisation of Python dataclasses: a
copy would drift).

**D45. Speech backends behind one ABC, one per engine, each reading its own
`additional_config` table (1.2).** The speech worker (`python -m omnia_infer.engines.stt.worker`) runs
one model behind one `Recogniser` (`workers/stt/recognisers/`): an ABC with `from_args`, `load`,
`describe`, `decode` (PyAV to 16 kHz mono by default) and `recognise`, returning a
`Recognition`. Each backend is one subclass registered under its engine's registry name, which
the engine passes as `--engine` (a test ties the two sets); the worker's `SpeechWorker` builds
the request and the OpenAI-shaped reply, whatever backend ran. Every speech engine builds its
command line from one template, `SpeechToTextEngine._worker_argv` (the recogniser, the weights'
folder, the model's id, the port, then the engine's own flags), and passes the variant's
`additional_config` as `--additional-config` (JSON); a recogniser reads only its own table,
`stt.<engine>`, and warns about keys it does not know, as D41's optimisations do. The worker's
venv copies no `core/registry.py`, so the registry is a plain mapping with a decorator. *For:*
a new runtime is one recogniser and one engine, with no switch to edit; model-specific options
stay out of the engines' `Options` (which keep only where the weights are). *Against:* the
recogniser packages cannot carry their key's name when they import the package of that name
(N3): `whisper_ct2/` is `faster_whisper`, `whisper_mlx/` is `mlx_whisper`. *Rejected:* a
worker package per runtime (five copies of the HTTP side and the reply), and engine-specific
flags for every model option (the command line would grow with each model).

*1.8 (D54):* the registry of recognisers is gone, and `--engine` and the packages with another name than
their engine's with it: an engine names its worker's class, and `python -m omnia_infer.engines.worker
<module>:<Class> --settings '{...}'` runs it. What a person may configure is the engine's `options.py`,
one dataclass; a model's own table in the catalog (`stt.<engine>`) is laid over it by the server, and the
worker reads one settled whole. What the recognisers of one family do alike is in the class they extend
(`WhisperRecogniser`, `PieceRecogniser`; section 6.5 draws them).

**D46. Phonemes in the transcription API, the reference G2P in the worker (1.2).** A phoneme
recogniser (capability `phonemes`: wav2vec2 on onnxruntime) answers `/v1/audio/transcriptions`
with what it heard as IPA: `text` is its phonemes with a space between them,
`phoneme_inventory` names its alphabet, and `verbose_json` adds `phonemes` (each with its start,
end and probability). A request may send `reference_text` (at most 1000 characters): the worker
turns it into `reference_phonemes`, word by word, with a `Phonemizer` chosen in one place,
`PhonemizerSelector`, by `OMNIA_INFER_G2P` (put on the worker's command line as `--g2p`):
espeak-ng through ctypes (`auto`, the default, and `espeak`: the alphabet the lv-60 recogniser
was trained on), else the CMU dictionary in pure Python (`cmudict`, English only; the fallback,
with one warning, when espeak-ng will not load), `reference_inventory` naming its alphabet when it
is not the heard one. The reference never reaches decoding, and a phoneme recogniser never gets a
`prompt`: a sounds check hears what was said, not what was expected. Every model listing row
gains `capabilities` (`prompt`, `word_timestamps`, `phonemes`), so a client sends a prompt only
where it is used and asks a phoneme model for sounds. Comparing the two (alignment, normalising
stress and tie bars, wording the differences) is the client's: Omnia's, in tested code. All of it
is additive (D38). *For:* one endpoint, one alphabet for the reference and the recogniser, the
G2P beside the model that needs it. *Against:* espeak-ng is GPL-3.0-or-later; it is loaded from
`espeakng-loader` in the engine's own venv, which the user installs, and omnia-infer ships none
of it and imports no GPL Python code (the CMU dictionary is the way out). *Rejected:* G2P in the
client (a second alphabet, and worse on words outside a dictionary), `phonemizer` (GPL Python),
`gruut` (a compiled dependency), `g2p_en` (nltk, ARPAbet only).

*1.8 (D54):* the phonemizers lie with the one engine that needs them,
`engines/stt/backends/wav2vec2_onnx/worker/phonemes/`.

**D47. On Apple silicon, GPU placement sees the machine's real memory use (1.2).** A Mac's one
device used to report all of its unified memory as free, and CPU-mode replicas are never counted
on any device, so a 16 GB Mac admitted a 4.8 GB text model beside a speech model, Kokoro and a
phoneme model while macOS, Anki and the CPU replicas held the rest, and swapped. The Apple probe
now reports `memory_used_mib` as the share the kernel does not count as available
(`kern.memorystatus_level`, the figure `memory_pressure` prints). Placement is unchanged: its room
on a device is the smaller of what is free there and what its residents have not declared, so it
now unloads an idle model first, waits for a busy one, and refuses a model bigger than what the
machine can free. *For:* the OS, Anki and every CPU replica are in the figure, with no new
setting. *Against:* the figure moves with whatever else the Mac runs, so a load that fitted a
minute ago may now unload an idle model first. *Rejected:* `vm_stat`'s free, inactive, purgeable
and speculative pages (they leave out what the compressor can give back: 3.2 GB against the
kernel's 6.4 GB on the same Mac at the same moment, so loads the kernel can satisfy would be
refused), and a fixed reserve for the OS (wrong on every Mac but one).

**D48. Candidate transcripts scored by the speech model, and a sound-alike table in the gateway
(1.3).** A client that knows what a clip should say (Omnia's Voice Answer, its "Acoustic check")
can ask how well the audio fits it without biasing what is heard: `POST /v1/audio/score` takes a
transcription's form (`file`, `model`, `language`) with one `candidates` field per candidate
(at most 16, each at most 1000 characters, the clip at most one 30 s window) and answers each
candidate's mean natural-log probability per token, teacher-forced through the Whisper decoder
on the clip encoded once (length-normalised, so `exp(a - b)` compares two candidates of any
length). Both Whisper engines score alike: faster-whisper through CTranslate2's `Whisper.align`
(its `text_token_probs`, as word timestamps use them) and mlx-whisper through the decoder's
logits, each token's probability over the text tokens only. Without a `language` a multilingual
model detects it, and the reply says which. The catalog's new `score` capability marks every
Whisper and Distil-Whisper model; a recogniser without `scores` answers 400. Beside it, `GET
/v1/audio/neighbours?word=&limit=` names up to 8 English words that sound like a word, for a
client's `prompt` ("bounce, pounds, pounce, pounced."): a table built once by
`scripts/build/sound_alikes.py` from CMUdict (BSD-2-Clause) with a feature-weighted phoneme edit
distance (voicing 0.3, a nasal's place 0.4, an insertion 0.5 to 1.0, kept within 1.2), ranked by
closeness tier and then by wordfreq's frequency, shipped as package data under CC BY-SA 4.0
(wordfreq's data licence; the table's `data/NOTICE.md`) and answered by the gateway with no
model. Both are additive (D38). *For:* the score uses the model the client already runs, needs no
new weights, and leaves the heard transcript untouched; the table is 0.8 MB, read on first use.
*Against:* a score compares only what the client proposes, and the transcript's style (capitals,
a full stop) changes it, so a client scores candidates written as the heard text is; the table
is English only and its ranking follows one frequency list. *Rejected:* a separate scoring model
(another download for one number); CLEARPOND's one-phoneme neighbours ("pounds" is two edits
from "pounce"); ranking by frequency alone (a common word that sounds further off pushed out the
close ones); computing neighbours per request (the whole dictionary on every lookup).

**D49. Candidates scored by their sounds on a phoneme recogniser (1.4).** Whisper's language
prior wins for a rare word said alone: every Whisper model wrote a learner's "pounce" as
"Pounds", even Longman's own recording, and D48's teacher-forced score inherits the same prior
(15 % for "pounce"), while the wav2vec2 sounds recogniser heard the take as `p aʊ n s`, the
dictionary's own. So `POST /v1/audio/score` also runs on a phoneme recogniser (the `score`
capability on its row): the worker turns each candidate into phonemes with its reference G2P
(D46: espeak-ng, else the CMU dictionary; a candidate with a word the G2P does not know is not
scored on part of its sounds but answered `tokens` 0 at the floor), the recogniser maps them to
its vocabulary (`PhonemeTokens`: stress and tie marks dropped, a symbol it lacks split into the
longest ones it has) and scores each with the CTC forward algorithm (`CtcAlignment`: the sum over
every frame alignment, no language model) on the padded clip's frames, one window, under the
model's own distribution (the language mask applies only to `heard`), divided by the phoneme
count, so `exp(a - b)` compares two candidates as D48's score does. The same frames give `heard`,
the greedy phonemes a transcription would answer, and each row lists the `phonemes` it scored, in
the recogniser's alphabet, so a client compares the two without a G2P of its own. One endpoint for
both kinds of model: a client's Scoring model choice decides how candidates are weighed, and the
reply shape only grows (D38). *For:* no prior over words, the model and G2P already installed, one
forward pass for the scores and what was heard. *Against:* the score is only as right as the G2P's
pronunciation (the first CMUdict pronunciation, General American), and per-phoneme normalisation
favours a longer candidate slightly. *Rejected:* a new endpoint (the request and the reply are the
score's, and the Scoring model already picks the scorer); Viterbi best-path alone (one alignment's
probability is noisier on short clips than the sum); scoring under the English mask (a candidate's
symbol outside the mask would score at the floor).

**D50. Live transcription: a WebSocket, a streamer per utterance, a final pass (1.5).** A
spoken question should show its words while it is spoken, then be corrected once it ends. So
`WebSocket /v1/audio/stream` takes a `start` frame, PCM in binary frames and `finish`, and answers
`ready`, `partial` events (the whole text so far, tentative), one `endpoint` and one `final`. The
gateway does not decode: a `TranscriptStreamSession` forwards the audio to the model's worker as
`POST /v1/audio/stream` calls through the `Pipeline` (each call loaded on demand,
admitted, counted and placed like any request; the worker takes one at a time), one feed per 320
ms of audio, or everything that waited when the worker is behind, so a slow model costs partials,
never audio. On the worker, `StreamSessions` holds each open utterance's audio and its `Streamer`,
the one ABC: `RedecodeStreamer` (omnia-infer's own: the model's whole pass over the audio so far,
any engine) or a native one that carries the model's state from chunk to chunk
(`NemoCacheAwareStreamer`, NeMo's cache-aware FastConformer; `ParakeetMlxStreamer`, parakeet-mlx's
local-attention stream). `OMNIA_INFER_STT_STREAMING` picks it, `auto` taking each engine's measured
winner (`Recogniser.auto_streamer`): on a Mac the whole pass every 320 ms beat parakeet-mlx's own
stream on both speed and words (134 ms at 2.7 % against 322 ms at 4.2 %), on CUDA Nemotron's
cache-aware decoding won (35 ms a chunk at 0.9 %). The endpoint is the worker's: where the voice
was last heard (a 20 ms frame at least a tenth of the loudest so far), so a long last token does
not delay it, and the gateway sends it once that is `endpoint_ms` behind the audio. The final pass
decodes the whole utterance again, with the streaming model's full context by default (better
than whisper-large-v3 on both machines: 2.7 % against 3.3 % on a Mac, 0.9 % against 3.3 % on
CUDA, at a tenth of its time), or with the start's `final_model`. A model's `stream_languages`
(catalog data) say what it streams; a start in another language is `language_unsupported`, so a
client falls back to a whole recording for Vietnamese, which no live model hears (99 % WER and
more; whisper-large-v3 1.2 %). The handshake is checked by `SocketGuard`, `AccessGuard`'s twin on
the WebSocket scope, under the `WEBSOCKET` method's scope row; a Python gateway worker serves the
socket itself (PathSplit gives it every non-HTTP scope), the Go worker tunnels it to the
supervisor. *For:* one request path for every model call, so placement, idle unload and tenancy
see a stream as requests; any recogniser streams on day one; the decision of which decoder runs
is measured per engine and switchable. *Against:* a feed is an HTTP call (about a millisecond on
loopback); a stream's feeds count as requests against a tenant's limits; the whole-pass streamer's
cost grows with the utterance (fine for a question, not for dictation of minutes).
*Rejected:* a WebSocket from the gateway to the worker (the workers speak stdlib HTTP, and a
session's calls need no more); a streaming model that only streams (the final pass would need a
second model loaded); whisper-large-v3 as the default final pass (worse and ten times slower).

**D51. Text off a page: a new kind, the system's own reader where it is faster (1.6; two engines
since 1.8).**
Omnia wants the words of a scanned book page (or a phone's photo of one, or a PDF's page) as text
it can make cards of, in reading order, with where each word stands. So `ocr` is a model kind of
its own, `POST /v1/ocr` its route: a multipart form like a transcription's (a page is a file, not
JSON), forwarded whole to the model's worker, which answers blocks (paragraphs) of lines of words,
each with its box and confidence, and the plain text. Engines were measured on made pages
(public-domain text in one and two columns, clean, scanned and badly scanned, `scripts/bench/
ocr_engines.py`): PP-OCRv6 small (RapidOCR on ONNX Runtime) was the most accurate everywhere
(0.11 % CER, every paragraph, 1.2 s a page on an M4's CPU); Apple's Vision nearly as accurate at a
quarter of the time (0.35 %, 0.31 s) and the only one that kept Vietnamese diacritics; Tesseract
collapsed on bad scans (53 to 93 %) and needs a system install on every OS; docTR was slower and
less accurate (0.95 %, 4.2 s). So two engines side by side, `apple_vision` on a Mac and `rapidocr`
everywhere, each with its own locks and its own `PageReader`, and the one model names them in that
order: a machine runs the first that its platform has, so a Mac fetches no weights. Each is tried
once it is installed; where Vision cannot be reached, the log says so and `rapidocr` is prepared
instead. `OMNIA_INFER_OCR_READER=model` leaves Vision out. (1.6 to 1.7.2 had one engine whose worker
chose between two readers; a Mac that prepared it keeps its environment, which is `apple_vision`'s
from the first start of 1.8 on.) Reading order is the kind's own, the same for both: the median
slope of the long lines undoes a scan's tilt (1.6 degrees closes a column
gutter over a page), then a recursive XY-cut prefers a column gutter, then the widest horizontal
gap wider than the page's usual line gap (a heading, a section, a page number), and in each leaf
pieces of a row are joined and a paragraph starts at a wider gap or an indented first line. The
page is decoded in the worker (Pillow, EXIF orientation applied; pypdfium2 renders a PDF's page
at the request's dpi), at most 50 million pixels. *For:* one route, one catalog row, one place a
model runs; the fastest reader on each machine, switchable; a reading order that does not depend
on which reader ran. *Against:* a Mac told to read with the model prepares and fetches it first; a
Vision reply's confidences are coarse (Vision rounds them); no PDF text layer is used, so a
born-digital PDF is recognised too (exact, but slower than extracting it). *Rejected:* Tesseract
(system dependency, bad scans); a JSON body with base64 (a third larger, and unlike the
transcription route it sits beside).

**D52. Speech or noise, followed live: a small model beside the recognisers (1.7).** A hands-free
answer starts when a sound looks like a voice, and by level and spectrum alone a breath, a rub of
the microphone or chewing looks like one: of 60 kept recordings in which nobody spoke, Omnia's
rule-based gate started a turn on 48 and Silero VAD, over this route, on 2; of the recordings with
words, neither lost one. So `vad` is a model kind,
and `WebSocket /v1/audio/activity` its route: an `ActivityStart`, PCM in binary frames, and back
one `ready` and then `activity` events, each the next 32 ms windows' speech probabilities, numbered
from the first sample so a client can lay them over its own audio. The server judges nothing more:
the threshold, how long a word must last and when a turn ends stay the client's. It is D50's shape
again, and its code: `AudioSocket` serves either socket, `WorkerStream` is what a session's calls
to its worker share (`streams/transcript`, `streams/activity`), and the client's `AudioStream` is
the base of both. A feed goes out the moment the audio that waits completes a window (the worker
says how much its resampler holds back), with whatever else arrived meanwhile, so an answer
follows its sound by about 11 ms on an M4 (p95 16) and a slow worker never falls further behind.
A detector is an engine (`VoiceDetector` is what its worker extends), one so far: Silero VAD v6.3
(MIT, 2.2 MB, its own ONNX file pinned at the release's commit), a tenth of a millisecond a window
on one thread, each listen with its own recurrent state. (Until 1.8 the choice was a registry inside
one worker, `OMNIA_INFER_VAD_DETECTOR`, and Silero ran from `sentence_onnx`'s locks.) A
windowed-sinc `Resampler` in numpy brings the microphone's 44.1 or 48 kHz to 16 kHz without folding
hiss onto the voice. *For:* one small model on any CPU; the same path for placement, idle unload,
tokens and tenancy; a native detector is one subclass. *Against:* about 30 worker calls a second
while someone records, each a request against a tenant's limits; the first listen after an idle
unload waits about two seconds for the process. *Rejected:* a probability per HTTP request (a
connection a window, and no state between them); running the model in the gateway (it holds no
engine's packages); a turn detector on the server (every client's rules differ, and Omnia's exist).

**D53. Vietnamese speech: VieNeu-TTS from its engine up, with its preset voices only (1.8).**
VietTTS could no longer be installed (a release it pins no longer builds), and Piper has one
Vietnamese voice, a plain one. VieNeu-TTS v3 Turbo speaks at 48 kHz on ONNX Runtime, in 25 voices
from three regions. Its code, its weights, its codec and its preset voices are under Apache-2.0,
and its card says that the people behind the voices agreed. In a listening test on 40 dictionary
meanings, heard by Whisper large-v3, nine of its voices were understood better than the online
voices they were compared with (likeness 0.89 to 0.94, against 0.69). The package's entry fetches
its model and takes a voice from any recording, so the worker starts one layer lower: the engine on
the pinned folder, the package's own rules for cutting a text and saying it, and one of the
presets. The locks leave out what that layer never imports (gradio, librosa, the hub's client), so
an environment is 100 MB to fetch and holds no PyTorch, and nothing in it can reach the hub. A
voice is named as it is written or in ASCII, in any case. The model has one pace: another one is
`atempo`, in the PyAV that also writes the compressed formats. *For:* one folder and one catalog
entry; a short text in under half a second on an M4. *Against:* the layer used is private to the
package, so a new version is to be read, not only pinned; 1.5 GB of memory while it runs; on a
machine whose processors are all busy it is slower than speech. *Rejected:* the int8 graphs (they
need VNNI, and were understood less well); the PyTorch build for a graphics card (gigabytes, for
texts that take a second); a voice taken from a recording, which is a person's to give; keeping
`viet-tts` as another name for it (its two voices are other people's).

**D54. The tree is the flow (1.8).** The flow this document draws could not be found in the code. "The
gateway" lay in eight places of four packages; an engine lay in one tree and its worker in another, so
each was written in two places; a size rule of six folders per folder had filed text recognition under
`image/` and voice activity under `stt/`. Since 1.8 each box of the flow is one folder at the top, with its
parts inside, and every name says the same in this document, the code, the tests and the log. Four things
hold it:

- **One engine, one folder.** `engines/<kind>/backends/<engine>/` has everything about it: what it offers,
  what a person may configure, its locks, how it is installed and started, and in `worker/` what runs in
  its own environment. It is found by its place; no list and no shared file names it. What several engines
  share is in the class they extend.
- **Two environments in one folder, honestly.** A `worker/` folder is an island: it imports itself, the
  kind's and `engines/worker/`, its options, the client, two files of `core/` that need no package, and the
  packages its lock pins, nothing else. The worker side of every engine is copied once per version and each
  environment is pointed at the copy, as before; what the copy holds is one rule (`WorkerPackage.files`),
  and a test imports every copied file in an interpreter without packages.
- **One way for a request.** The gateway's `Pipeline` takes it through steps, one class each: which model
  (`Resolve`), whether its tenant may (`Quota`), what the reply used (`Account`), a place and the send
  (`Dispatch`). A place is asked for through one interface, `Admission`, that the coordinator answers in the
  same process and the line answers in a gateway worker; it is held as a `Grant` and settled with what
  became of the request. One class sends to engines, one loop sends again what never arrived.
- **Few rules, each a test.** Imports go down; the first two levels are named; what comes in variants has a
  `base.py` and a folder for each; at most five modules beside each other, seven folders deep.

It takes back parts of earlier decisions: the wheels of our extensions (D41), the registry of recognisers
(D45), the one worker address per kind (D51, D52). *For:* a newcomer finds
the box the picture names; a new engine is one folder and a new model one entry, with no `if` elsewhere; a
new step or a new way to choose a replica has its place. *Against:* every internal path moved at once, so a
branch from before 1.8 does not merge; internal Python was never promised (D38), and no old path is kept.
*Rejected:* the layers of before, repaired (fewer files move, and the flow stays spread over `server/` and
`inference/`); folders by kind of model at the top (the gateway and the coordinator would be written once
per kind); an abstract class where nothing varies, such as above the steps, the admin pages or the parts
of the home.

**D55. TinyASR: another's library compiled here, an extra beside Whisper.** The engine `tinyasr` runs
Telegram's TinyASR (Rust, no dependencies, Apache-2.0) on a processor: a model is 30 to 40 MB for its few
languages, and a worker took 151 MB at its peak on an M4 (load, a 29 s and an 86 s clip). It is one more
choice; no default changes. On a single spoken word it often answers with nothing, so Whisper stays the
better one there, and its accuracy on whole sentences is not measured here. Upstream publishes neither
wheels nor libraries, the package `tinyasr` on PyPI is a third party's under GPL-3.0, and the one release
on crates.io is from before upstream's change to Apache-2.0. So it goes the way of the KV keys (D43): the
crate `native/rust/tinyasr` hands upstream's Rust interface to Python (PyO3, abi3), maturin builds a wheel
for macOS arm64, Linux x86_64 and Windows x86_64, `release.yml` publishes them on the tag
`tinyasr-v<version>`, and the engine's locks pin each by its sha256. The source is in
`native/rust/tinyasr/upstream/`, with its licence: `upstream.toml` names the commit and every file's
sha256, and `test_vendored_source.py` holds the folder to it. The weights are the makers' own files, at a
fixed revision. A request names the language or is heard in the model's first: the model never guesses.
`prompt` is text whose rarer words it listens for. *Until the first wheels are published the engine has no
build*, and its model is listed as having none for the machine: a lock pins published files, never one of
somebody's own computer. *For:* no new way to release, three platforms from the start, memory safety
across the border. *Against:* some 17,000 lines of others' source in the repository, updated by hand; a
wheel's tag comes before the lock that names it. *Rejected:* a git dependency (cargo fetches the
repository's whole history, about 2 GB with its models, on every runner); the C interface through
`ctypes` (its pointers are ours to keep alive, and maturin packs a Python module as easily); a member of
the release kits (built on Linux alone, for programs of the gateway, not for an engine's environment).

---

## 10. Open questions

1. **Replicas spanning nodes.** Multi-node tensor or pipeline parallelism needs the engine's own
   distributed runtime (Ray or torch distributed). Does an agent group (a "gang") become a
   placement unit, or is that left to Kubernetes-native tools?
2. **Several gateways.** *Answered in 0.18:* shared through the supervisor, and exact. Gateway
   workers ask it for every admission (D29), so the counts, the rooms, the doors and the KV
   index stay one copy; quotas are leased from its ledger (D24).
3. **Coordinator high availability.** Standby with a journaled desired state, or accept that a
   coordinator restart only pauses placement?
4. **Which KV library.** LMCache and Mooncake both integrate with vLLM through its connector
   interface; which one first, and do we need either before P/D?
5. **Elastic KV memory on the desktop.** Is virtual-memory-backed KV (kvcached-style) stable
   enough across the desktop's engines (llama.cpp, MLX) to change how placement counts memory?
6. **Mode header in a cluster.** Is `X-Omnia-Mode` enough, or do clients need a general
   placement hint (`device`, `node`, `quality`)? How does Omnia express "fast" versus "cheap"?
7. **Windows as an agent.** Engines differ (no vLLM on Windows); is a Windows agent a CPU and
   llama.cpp node only?
8. **Tenant isolation of shared prefixes.** When is serving one tenant's cached prefix to
   another acceptable, if ever? *0.17:* deferred again: the cache stays shared across tenants,
   as it is inside the engine, because vLLM's events cannot be told apart by salt and the
   policy is still open.
9. **Kubernetes depth.** Is the agent DaemonSet worth keeping on Kubernetes, or should engine
   pods be managed by Kubernetes directly with omnia-infer as gateway and endpoint picker only?
10. **Pipelines in the gateway.** Do multi-model pipelines (voice turn, picture card) belong in
    the server, or should the client (Omnia) keep composing them?
    *1.7:* answered for a voice turn's end: the client decides it from the server's probabilities
    (D52). Still open for the rest.
11. **Token-in, token-out.** Should the gateway render chat templates and tokenise (sending
    token ids to engines that accept them, as SGLang's gateway does), which makes precise prefix
    routing and tool-call parsing engine-independent, at the cost of carrying tokenizers and
    templates per model in the gateway? *0.17:* the interim answer is the engine's own
    `/tokenize` (D26). *0.19:* answered for routing: the routing process renders and tokenises
    (D31, D32), and the engine's `/tokenize` is the fallback. Still open: forwarding the tokens
    to the engine (the request still travels as text, and the engine renders it again).
12. **Capacity measurements.** Who produces the per-device `bench` tables a planner needs on a
    cluster with mixed hardware, and how stale may they be before they mislead? *1.1:* partly
    answered for one host: decode speed is estimated from vendor tables and corrected by a
    calibration after each prepare (D40); throughput under load, and a cluster's nodes, remain.
13. **Cost-weighted fair share.** 0.16 counts a request as one unit of a tenant's share. Should
    a share be counted in tokens or in slot-seconds, so a tenant of long generations cannot take
    more of a replica than one of short ones, and how is the cost known before the reply?
14. **A credit fast path, or binary frames, and when.** 0.18 pays an admit round trip per
    request and the supervisor's CPU per request bounds the whole (section 6.13). Should workers
    admit locally from slot credits the supervisor leases them (exact only while a room is not
    contended), or should `omnia.gateway.v1` move to binary protobuf frames first, and at what
    measured supervisor share does either pay for the decisions it would make approximate?
    *0.19:* partly answered: the per-request frames are written and read by hand (the
    supervisor's CPU −11% a request on the laptop rig, short of the 20% hoped for); a credit
    fast path and binary frames stay for 1.x, the trigger unchanged (the supervisor's CPU per
    request bounding the whole at N = 8 or more).
    *1.1:* the trigger is met. With the Go gateway worker (D44) the workers cost about a tenth
    of what Python's did and the supervisor (about 400 µs a request on the shared server, 200 µs
    on a desktop) bounds the whole already at N = 4: N = 4 serves 9% more than N = 2. The next
    step is the supervisor's, not the workers'.
15. **Gateways on other hosts.** 0.18's workers share one host's socket and dial the supervisor
    on loopback. Gateways behind a load balancer on other hosts need the stream over TLS with
    a credential of their own, a shared lockout and a story for the KV index's keys: which
    first, and is the stream the right transport across a network?
16. **A minor-version skew window.** 1.0 guarantees rolling upgrades within a minor only: a node
    must share the coordinator's `major.minor` (D37, D38), so a minor upgrade stops the cluster's
    nodes together. Should a coordinator take nodes one minor older (N−1) for the length of an
    upgrade, which needs every additive field of the newer minor to be optional on both sides
    and tested across the pair, and is that worth more than a planned window?
17. **Every Windows gateway worker accepting.** asyncio's proactor ties a shared socket to one
    worker's completion port, so on Windows one worker serves and the rest stand by (D36). The
    selector loop lets them all accept (at most 512 sockets each), but on CI's two-core Windows
    runner it left workers' loops stalled for 10 s and more, for a cause not found. Is it a
    runner artefact, select's fairness under a shared listener, or something in the worker; and
    is a per-worker port behind the supervisor (one hop) worth more on Windows?
    *1.1:* answered for the Go gateway worker (D44): it adopts the shared socket with
    `WSASocketW` and accepts with blocking calls, so every worker accepts (19.6× the Python
    workers' rate on a 20-core PC at N = 2). The limit stays the Python workers'.
18. **Per-node speed in a cluster.** 1.1's estimate and calibration judge the coordinator's own
    host (D40). With mixed nodes, should each agent report its devices' names and its own
    calibrations in its snapshot, so the listing says a speed per node, and which node's speed
    decides `viable` for the cluster: the fastest that holds the model, or any?

---

## 11. Sources

This design draws on public, open-source serving designs, described here in our own words. No
code is copied from them.

**Routing, gateways and Kubernetes**

- Gateway API Inference Extension: <https://github.com/kubernetes-sigs/gateway-api-inference-extension>,
  docs <https://gateway-api-inference-extension.sigs.k8s.io/>; endpoint picker protocol and
  model-server protocol proposals in its `docs/proposals/`.
- llm-d: <https://github.com/llm-d/llm-d>, <https://llm-d.ai/>; its router (endpoint picker,
  formerly the inference scheduler) <https://github.com/llm-d/llm-d-router>; KV cache indexer
  <https://github.com/llm-d/llm-d-kv-cache>.
- Kubernetes Gateway API: <https://github.com/kubernetes-sigs/gateway-api>; Envoy external
  processing filter: <https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/ext_proc_filter>.
- vLLM production stack: <https://github.com/vllm-project/production-stack>.
- KServe: <https://github.com/kserve/kserve>. Ray Serve LLM:
  <https://docs.ray.io/en/latest/serve/llm/index.html>.
- LiteLLM proxy: <https://github.com/BerriAI/litellm>.

**Engines**

- vLLM: <https://github.com/vllm-project/vllm>, docs <https://docs.vllm.ai/> (architecture
  overview, automatic prefix caching, disaggregated prefill and KV connectors, speculative
  decoding, plugin system, custom ops, attention backends, metrics, sleep mode).
- SGLang: <https://github.com/sgl-project/sglang>, docs <https://docs.sglang.io/> (router,
  PD disaggregation, HiCache, radix cache eviction, speculative decoding, platform plugins).
- llama.cpp server: <https://github.com/ggml-org/llama.cpp/tree/master/tools/server>.
- NVIDIA Dynamo: <https://github.com/ai-dynamo/dynamo>.
- Triton Inference Server: <https://github.com/triton-inference-server/server>.
- Hugging Face TGI: <https://github.com/huggingface/text-generation-inference>.

**KV cache**

- LMCache: <https://github.com/LMCache/LMCache>, docs <https://docs.lmcache.ai/>.
- Mooncake: <https://github.com/kvcache-ai/Mooncake>, docs <https://kvcache-ai.github.io/Mooncake/>;
  the FAST '25 paper "Mooncake: Trading More Storage for Less Computation".
- kvcached (elastic KV memory through GPU virtual memory): <https://github.com/ovg-project/kvcached>.
- PagedAttention: Kwon et al., "Efficient Memory Management for Large Language Model Serving with
  PagedAttention", SOSP 2023.
- SGLang / RadixAttention: Zheng et al., "SGLang: Efficient Execution of Structured Language Model
  Programs", NeurIPS 2024.
- Prefill/decode disaggregation: Zhong et al., "DistServe", OSDI 2024; Patel et al., "Splitwise",
  ISCA 2024.

**Desktop and multi-model hubs**

- Ollama: <https://github.com/ollama/ollama>. LocalAI: <https://github.com/mudler/LocalAI>.
- llama-swap: <https://github.com/mostlygeek/llama-swap>.
- Xinference: <https://github.com/xorbitsai/inference>.

**Contracts and concurrency** (sections 6.13 and D10, D16; the per-system evidence, with a
source for each fact, is in [research/components-and-languages.md](research/components-and-languages.md))

- proto3 JSON mapping: <https://protobuf.dev/programming-guides/json/>.
- Connect protocol: <https://connectrpc.com/docs/protocol/>.
- buf breaking-change rules (including the JSON wire rules): <https://buf.build/docs/breaking/>.
- PEP 779, free-threaded Python supported: <https://peps.python.org/pep-0779/>.
- uvicorn's multi-process supervisor (the parent binds and passes the socket):
  <https://github.com/encode/uvicorn/blob/master/uvicorn/supervisors/multiprocess.py>.

**Speed estimates** (D40; read 2026-12-14, described in our own words)

- Roofline model: S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual
  Performance Model for Multicore Architectures", CACM 52(4), 2009.
- llmfit, at commit `bfb9fc4`: <https://github.com/AlexsJones/llmfit>. Its decode estimate is
  a GPU bandwidth (from a name table) divided by the weights' size, times one efficiency
  constant (0.55 by default, user-tunable), times a run-mode factor (1.0 on the GPU, 0.5 for a
  CPU-offloaded part, 0.3 for CPU only); an offloaded model's time is the GPU part's plus the
  RAM part's over a DDR bandwidth (measured, or 50 GB/s); two mixtures of experts carry fitted
  constants of their own (0.72 and 0.62). We keep its shape (bandwidth over bytes, the split
  time), and add the KV bytes and per-backend priors.
- Ollama, at commit `6c4c2f5`: <https://github.com/ollama/ollama>. It no longer estimates GPU
  layers itself: it lets llama-server's `--fit` choose the placement and reads the layers
  offloaded from its log (`llm/llama_server.go`). We keep our own `needs_mib` fit and offload.
- llama.cpp `--fit` (build b12977, pinned): <https://github.com/ggml-org/llama.cpp>, the
  reference for fitting context and offload to a device's memory.
- llama.cpp's scoreboards, the priors' data: "Performance of llama.cpp on Apple Silicon M-series"
  <https://github.com/ggml-org/llama.cpp/discussions/4167> and "Performance of llama.cpp on
  Nvidia CUDA" <https://github.com/ggml-org/llama.cpp/discussions/15013>.
- Hardware figures: each `HardwareTable` row's own vendor page (Apple newsroom, NVIDIA and AMD
  product pages), and JEDEC JESD79-4 (DDR4) for the processor's prior.

**Benchmarks and metrics**

- inference-perf: <https://github.com/kubernetes-sigs/inference-perf> (load types, rate sweeps,
  TTFT/TPOT/ITL, goodput).
- vLLM benchmarking docs: <https://docs.vllm.ai/en/latest/benchmarking/>.
- OpenTelemetry: <https://opentelemetry.io/>; Prometheus exposition format:
  <https://prometheus.io/docs/instrumenting/exposition_formats/>.
