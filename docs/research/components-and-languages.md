# Research: how serving systems build each component, in which language, and where the seams are

> Written 2026-12-09 from public primary sources (official docs, design docs and RFCs, source on
> each project's main branch). It feeds omnia-infer 0.13+ planning. "(?)" marks what could not be
> confirmed. Source tags such as `[V4]` resolve in **Sources** at the end. Paths like
> `inference/agents/messages.py` are omnia-infer's, relative to `src/omnia_infer/`.

**Contents**

- [0. What changed since architecture.md §8 was written](#0-what-changed-since-architecturemd-8-was-written)
- [A. The matrix: system × component](#a-the-matrix-system--component)
- [B. Patterns that recur](#b-patterns-that-recur)
- [C. Recommendations for omnia-infer](#c-recommendations-for-omnia-infer)
- [D. System by system: a request's journey](#d-system-by-system-a-requests-journey)
- [Sources](#sources)

---

## 0. What changed since architecture.md §8 was written

The §8 table of `docs/architecture.md` is now out of date in several places. The design doc should
be corrected when it is next edited (in the same PR as a behaviour change, as usual).

| System | Change | Source |
|---|---|---|
| vLLM | **A Rust frontend, `vllm-rs`** (axum/tokio/tonic), merged 2026-05-21 and opt-in through `VLLM_USE_RUST_FRONTEND=1`. It replaces the N Python API-server processes of `--api-server-count` with one process. It talks to the unchanged Python EngineCore over the same ZMQ + msgpack boundary. It also serves a gRPC API (`vllm-proto` crate). The RFC says "a single Rust frontend matches or exceeds 32 Python api-server processes". | [V15][V17] |
| vLLM | `vllm-project/router` is a **Rust fork of SGLang's model gateway**. The vLLM semantic router is **Go** (v0.5); its earlier Rust/candle cgo binding is gone (?) and its models now run in a Python runtime over HTTP. | [VR1][SR1][SR3] |
| SGLang | The Rust model gateway left the repo and became **SMG (Shepherd Model Gateway)** at lightseekorg/smg. SGLang now ships a new, smaller Rust `sgl-router`, plus an opt-in **Rust HTTP server inside the scheduler process** (PyO3, `SGLANG_RUST_SERVER`). | [S10][S11][S12][SMG2] |
| Dynamo | **KVBM was removed in v1.7**; KV offload now goes through LMCache or FlexKV. The request plane defaults to **TCP + msgpack**, the event plane to **ZMQ**, discovery to **etcd** (with Kubernetes as an option). NATS is opt-in. | [D16][D4] |
| TGI | **The GitHub repo is archived** (last release v3.3.7, 2025-12-19). It points users to vLLM or SGLang. | [G1] |
| TensorRT-LLM | Now **PyTorch-based**, with a Python `PyExecutor` over C++ managers bound with nanobind. The Triton TRT-LLM backend moved into the TRT-LLM repo. | [TL4][TL5] |
| GIE | **Split up in v1.6.0.** The full endpoint picker (EPP) and BBR moved to llm-d (`llm-d-router`, `llm-d-inference-payload-processor`). GIE keeps the InferencePool API, a lightweight EPP and the **conformance suite**. | [GI1] |
| llm-d | `llm-d-inference-scheduler` became **`llm-d-router`**, and the KV indexer moved into it. **WVA is deprecated**: KEDA reading EPP metrics is now the autoscaler. | [LD1][LD7] |
| Envoy AI Gateway | Renamed **"Agent Router"** (theagentrouter/agent-router). The API group and CRDs are unchanged. | [EA1] |
| Ollama | **No Go/cgo GGML runner any more** (PR #16031, v0.30.0, 2026-06). GGUF models run in upstream **`llama-server` as a child process over loopback HTTP**. Safetensors models run in Ollama's Go + cgo MLX runner. | [O4][O3][O5] |
| LocalAI | Edgevpn federation was replaced by **libp2p invite links** and a **PostgreSQL + NATS distributed mode**. | [LA5][LA6] |
| LMCache | The in-process engine was dropped in **v0.5.7**; only the **multi-process server** remains (gRPC + CUDA IPC). | [LM1][LM5] |
| LiteLLM | A **Rust core** exists: an axum gateway plus a PyO3 bridge. It is 61% complete; its fast path covers `/v1/messages` only. | [LL4][LL5] |
| llama.cpp | **Router mode** shipped (2025-12): one child `llama-server` per model, proxied over loopback HTTP and controlled over stdio. | [LC1][LC7] |

---

## A. The matrix: system × component

The full matrix would be 25 systems × 15 components, too wide for one table. It is split into five
tables by component group, all with the same row order:

1. omnia-infer, the reference row.
2. vLLM and its satellites: production stack, `vllm-project/router`, semantic router.
3. SGLang and SMG; then Dynamo; llm-d; GIE; KServe; Ray Serve LLM.
4. TGI; Triton; TensorRT-LLM.
5. Ollama; LocalAI; Xinference; LMCache; Mooncake; LiteLLM; BentoML; TEI; llama.cpp server;
   Envoy AI Gateway; llama-swap.

Each cell reads **language · concurrency · interface (schema)**. "—" means the system does not
have that component.

Abbreviations:
- **aio**: asyncio.
- **mp**: multi-process.
- **ext-proc**: Envoy's external-processing gRPC stream.
- **OAI**: OpenAI-compatible HTTP + SSE.
- **in-proc**: in-process call.

### A.1 Front door: (1) HTTP/API frontend, (2) router / load balancer

| System | (1) HTTP/API frontend | (2) Router / load balancer |
|---|---|---|
| **omnia-infer 0.11/0.12** | Python FastAPI/uvicorn · one aio process · OAI + `/admin` (OpenAPI snapshot `docs/openapi.json`) | Python · in-proc in the gateway · 0.11: least loaded; 0.12: filter → scorer → picker plugins (`inference/serving/routing/`, pure), approximate prefix and session affinity |
| **vLLM** | Python FastAPI · aio; `--api-server-count` N processes sharing one `reuse_port` socket [V1][V2]; **or** Rust axum/tokio `vllm-rs`, one process (opt-in) [V15] | Python, inside each API server: the DP load balancer scores engines by in-flight and waiting counts plus KV use, using stats from the DP coordinator (ZMQ XPUB, msgpack) [V5][V7] |
| vLLM production stack | (uses the vLLM pods) | **Python** FastAPI + aiohttp · aio plus a K8s-watch thread · HTTP proxy; round-robin, session, prefix, and KV-aware (via the LMCache controller) [PS1][PS2] |
| vllm-project/router | Rust axum/tokio | Rust · tokio · HTTP proxy, or **gRPC token-in** to the Rust frontend (`vllm-proto`); KV-aware from ZMQ/msgpack KV events [VR1][VR2][VR3] |
| vLLM semantic router | Go (standalone mode, the default) or Envoy C++ in front | Go · goroutines · Envoy ext-proc gRPC (protobuf) or its own listener; classifier models served by Python `vllm-srun` over HTTP [SR1][SR2][SR3] |
| **SGLang** | Python FastAPI · aio/uvloop in the main process [S1]; **or** Rust axum in the scheduler process via PyO3 (opt-in) [S11] | Rust `sgl-router` (in repo) · tokio · HTTP/h2c to `/generate` with `input_ids`; cache-aware radix tree from ZMQ/msgpack KV events [S12] |
| SMG (ex SGLang gateway) | Rust axum/tonic · tokio · OAI, Anthropic, Responses, Realtime | Rust · **gRPC token-in/token-out** to engines (`sglang_scheduler.proto`); K8s/Consul discovery; SWIM gossip mesh [SMG1][SMG2][SMG4] |
| **NVIDIA Dynamo** | **Rust** axum/hyper · tokio · OAI; launched from Python `python -m dynamo.frontend` [D2] | **Rust** KV-aware router (radix tree, cost = prefill − overlap + decode) · tokio · in the frontend or standalone [D6] |
| **llm-d** | Envoy (C++), agentgateway (Rust), Istio or NGINX · event loop · OAI [LD3] | **Go** EPP · a goroutine per ext-proc stream · Envoy **ext-proc** (protobuf); filter → score → pick; flow control and saturation detection [LD1][LD2][LD4] |
| **GIE** | any conformant Gateway (Envoy-class) | **Spec**: the endpoint picker protocol (ext-proc, header `x-gateway-destination-endpoint`) plus a lightweight Go EPP for tests [GI2][GI1] |
| **KServe** | Python model-server SDK: FastAPI/uvicorn, `--workers` processes, grpc.aio; OIP v1/v2 (protobuf + OpenAPI) [K1][K2] | LLMInferenceService delegates to a GIE/llm-d EPP behind a managed Gateway [K3][K4]; classic path: Knative activator and queue-proxy (Go) [K5] |
| **Ray Serve LLM** | Python ProxyActor per node (uvicorn) · aio; **or** HAProxy (C) managed by a Python actor (from 2.55) [RY3][RY7] | Python DeploymentHandle router in the caller · aio · power of two choices, prefix-aware or KV-aware routers; Ray actor calls (pickle) or direct gRPC [RY4][RY6] |
| **TGI** (archived) | **Rust** axum · tokio [G3] | — (single server; the Rust router *is* the batcher) |
| **Triton** | **C++** HTTP (libevhtp) and gRPC (KServe v2 protobuf) [TR5][TR1]; Python OpenAI frontend (FastAPI) calling the core in-proc through pybind11 [TR4][TR6] | — (per-model schedulers inside the core) |
| **TensorRT-LLM** | Python `trtllm-serve` FastAPI · aio [TL1] | Python disagg router and coordinator · aio · HTTP (aiohttp) to context and generation servers [TL5] |
| **Ollama** | **Go** gin · a goroutine per request · native `/api/*` + OAI + Anthropic [O1] | Go scheduler (two goroutines, channels): reuse or evict runners, no cluster routing [O2] |
| **LocalAI** | **Go** echo · goroutines · OAI and more [LA8] | Go: by model name; distributed SmartRouter (VRAM fit) [LA5] |
| **Xinference** | Python FastAPI · aio · OAI [XI1] | Python SupervisorActor (Xoscar) · round-robin over replicas [XI2] |
| **LMCache** | Python FastAPI admin API only [LM1] | — (offers a lookup to routers) |
| **Mooncake** | — | C++ Conductor: a global prefix KV indexer for routers (ZMQ SUB from engines, HTTP msgpack) [MC6] |
| **LiteLLM** | Python FastAPI · aio · `--num_workers` processes [LL1]; Rust axum gateway (beta, `/v1/messages` only) [LL4] | Python `litellm.Router` in-proc; shuffle, least busy, latency, usage (state in Redis) [LL2] |
| **BentoML** | Python uvicorn/Starlette · aio · N worker processes sharing a socket under Circus [B1] | Service to Service over HTTP (`bentoml.depends`) [B3] |
| **TEI** | **Rust** axum (HTTP) or tonic (gRPC), one or the other per build feature [E5][E1] | — |
| **llama.cpp server** | **C++** cpp-httplib · thread pool [LC2] | Router mode: C++ proxy to a child per model by `model` field; LRU unload [LC5][LC1] |
| **Envoy AI Gateway / Agent Router** | **Envoy C++** · worker threads with event loops [EA3] | **Go** ext-proc sidecar over UDS (model extraction, provider transforms) [EA2][EA3] |
| llama-swap | **Go** `http.ServeMux` [LS1] | Go reverse proxy to one upstream per model; swap groups [LS1] |

### A.2 Request processing: (3) tokenizer / detokenizer / multimodal, (4) scheduler / batcher, (5) executor, workers and their IPC

| System | (3) Tokenizer, detokenizer, multimodal | (4) Scheduler / batcher | (5) Executor and scheduler↔worker IPC |
|---|---|---|---|
| **omnia-infer** | none in the gateway (D15); engines tokenize. The 0.12 router hashes 512-character chunks (blake2b) with no tokenizer | engine-owned; the gateway admits up to the engine's sequence limit (`RequestQueue`, per-replica FIFO) | engines as **subprocesses**: HTTP/JSON + SSE on loopback (llama-server C++, vLLM, stdlib `ThreadingHTTPServer` workers for STT/TTS/images/embeddings) |
| **vLLM** | Python in the API server: a thread pool for tokenising (HF `tokenizers` = Rust via PyO3), a single-worker executor for multimodal, Jinja2 templates; detokenizer = Rust `DecodeStream` in an aio task [V10][V11]. Rust frontend: tokenizers, minijinja, `image` crates [V15] | Python scheduler on the EngineCore busy loop (separate process), separate input and output **IO threads that release the GIL** [V6] | frontend↔core: **ZMQ ROUTER/DEALER + PUSH/PULL**, `msgspec.Struct(array_like=True)` msgpack, tensors as out-of-band frames [V3][V4][V5]; core→workers: **shared-memory ring buffer `MessageQueue`** (pickle with out-of-band buffers), NCCL between GPUs [V8][V9] |
| production stack / router / semantic router | vllm-project/router: Rust tokenizer + chat template for gRPC token-in [VR2] | — | — |
| **SGLang** | Python TokenizerManager in the main process; DetokenizerManager is **its own process** [S2][S5]; Rust variant does both as threads [S11] | Python Scheduler process per TP/PP rank (overlap scheduling); rank 0 broadcasts through gloo (pickle) [S4] | TokenizerManager↔Scheduler↔Detokenizer: **ZMQ `ipc://`, pickle by default**, optional msgspec structs [S2][S3][S13]; TP over NCCL |
| SMG | **Rust** tokenizer and template (token-in gateway) [SMG2] | — | Python `smg-grpc-servicer` in the engine: gRPC in, ZMQ to the scheduler [SMG3] |
| **Dynamo** | **Rust** in the frontend: `dynamo-tokenizers` (HF tokenizers, SentencePiece, tiktoken), `dynamo-renderer` (minijinja); detokenization in the frontend [D9][D10] | engine-owned (vLLM, SGLang, TRT-LLM) | frontend→worker: **TCP request plane, TwoPartCodec + msgpack** (NATS opt-in); Rust ingress calls the Python handler through **PyO3**; the engine runs in-process in the worker [D4][D5][D7] |
| **llm-d** | Go EPP calls the engine's **render endpoint** over HTTP (`/v1/chat/completions/render`). It used cgo HF tokenizers before, then a Python UDS gRPC sidecar; both are deprecated [LD5][LD9] | flow control in the EPP: priority → fairness → ordering, a saturation gate (Go) [LD4] | vLLM pods; the P/D routing sidecar (Go) calls prefill then decode over HTTP [LD6] |
| **GIE / KServe** | — / KServe can deploy a standalone tokenizer service [K6] (?) | GIE flow control (moved to llm-d) | KServe: Python predictor processes, or vLLM pods (LLMInferenceService) |
| **Ray Serve LLM** | inside the vLLM engine in LLMServer (?) [RY5] | vLLM | LLMServer actor; vLLM GPU workers as **Ray actors** in a placement group; Ray core gRPC + **cloudpickle** [RY5][RY9] |
| **TGI** | **Rust** router (tokenizers crate, minijinja); shards detokenize incrementally [G3][G5] | **Rust** v3 queue + block allocator + radix prefix cache [G6] | router→shards: **gRPC/protobuf over UDS** (`generate.v3`: Prefill, Decode, FilterBatch …); Python shards; NCCL (?) [G2][G5] |
| **Triton** | OpenAI frontend: Python HF tokenizer [TR4] | **C++** dynamic and sequence batchers [TR2] | backends in-proc (C++); **Python backend = one stub process per instance over shared memory** ("because of GIL") [TR3] |
| **TensorRT-LLM** | Python HF; optional postproc **worker processes** for detokenization [TL6] | Python `PyExecutor` over C++ KV and batch managers (nanobind) [TL4] | proxy→ranks: **ZMQ, pickle + HMAC** by default, protobuf `trtllm.engine.v1` optional; ranks via MPI or Ray; NCCL [TL2][TL7][TL3] |
| **Ollama** | GGUF: C++ in llama-server (`/tokenize`); MLX: Go [O3] | in the runner (llama-server slots) | **child process per model over loopback HTTP/JSON** (llama-server C++; Go+cgo MLX runner) [O3][O5] |
| **LocalAI** | in backends (C++ llama.cpp, Python, Go, Rust) | in backends | **backend process per model, gRPC/protobuf `backend.proto`** on 127.0.0.1 [LA1][LA2] |
| **Xinference** | in the engine inside the ModelActor | engine | **Xoscar actor RPC** (TCP/UDS/UCX), **cloudpickle**; one sub-pool subprocess per model [XO1][XO2][XI3] |
| **LMCache / Mooncake** | — | — | — |
| **LiteLLM** | (provider-side) | — | HTTPS to providers |
| **BentoML** | user code | adaptive batching, `CorkDispatcher` in each worker [B4] | in-proc, or HTTP over UDS/TCP between Services (JSON or pickle) [B3] |
| **TEI** | **Rust** tokenizers on dedicated `std::thread` workers [E2] | **Rust** token-budget batcher on a dedicated thread [E3] | candle/ort in-proc; Python backend: **gRPC over UDS** (`embed.proto`) [E4][E6] |
| **llama.cpp server** | **C++** (vocab, Jinja templates, libmtmd for images and audio) [LC3] | **C++ single main-loop thread**, slots, continuous batching [LC3][LC4] | in-proc GGML backends; **ggml-rpc custom binary TCP protocol** to `rpc-server` for split offload [LC6] |
| Envoy AI GW / llama-swap | — | — | upstreams over HTTP |

### A.3 KV cache: (6) manager, transfer, offload tiers

| System | (6) KV cache manager · transfer · tiers |
|---|---|
| **omnia-infer** | engine-owned (llama.cpp slots, vLLM prefix cache); per-model window and KV type (`[context."<id>"]`); no transfer, no tiers |
| **vLLM** | Python `KVCacheManager`/`BlockPool` in EngineCore [V6]. KV events: **ZMQ PUB `[topic, seq, msgpack]` + ROUTER replay** [V12]. Connectors split into scheduler side and worker side: NIXL (RDMA/UCX data; handshake over ZMQ REQ + msgspec), LMCache MP, Mooncake, Offloading (CPU, then fs/obj/p2p) [V13][V14] |
| SGLang | RadixCache + HiCache GPU → host → L3 (mooncake_store, hf3fs, nixl, lmcache …) [S7]; PD transfer through Mooncake/NIXL: aiohttp bootstrap + ZMQ control + RDMA data [S8]; KV events over ZMQ/msgspec [S9] |
| **Dynamo** | the engines' own; KV events feed the Rust router; NIXL (C++) for P/D transfer; KVBM removed in v1.7 [D16][D11] |
| **llm-d** | Go KV indexer, embedded in the EPP: ZMQ SUB (pure-Go zmq4), msgpack event batches, chained FNV-64a block keys, LRU or Redis backend [LD5]; P/D KV via NIXL [LD11] |
| **TGI** | Rust block allocator + radix prefix cache in the router [G6] |
| **TensorRT-LLM** | C++ KV cache manager (nanobind); disagg transfer via NIXL, now through the Python transceiver [TL5] |
| **Ollama / llama.cpp** | llama-server slots, unified KV, host-RAM prompt cache, slot save/restore [LC1]; Ollama MLX: Go prefix trie + disk cache [O5] |
| **Ray Serve LLM** | vLLM's own; P/D via vLLM NIXL connector [RY13] |
| **LMCache** | **Python MP server per node** + CUDA/C++ kernels; vLLM connector → server over **gRPC/protobuf**; GPU KV mapped by **CUDA IPC handles**; L2 adapters (Mooncake, Valkey, S3, NIXL …); P2P reads via NIXL RDMA; FastAPI coordinator for membership [LM1][LM2][LM3][LM4] |
| **Mooncake** | **C++ Transfer Engine** (RDMA, TCP, NVLink, NVMe-oF …), zero copy, multi-NIC [MC1]; Store master (C++, coro_rpc, metadata only, HA by etcd or K8s lease) [MC3][MC4]; Rust `store-rs` [MC8]; Python via **nanobind** [MC7] |

### A.4 Cluster: (7) control plane, (8) node agent / supervisor, (9) discovery and membership, (10) autoscaler

| System | (7) Control plane / coordinator | (8) Node agent / worker supervisor | (9) Discovery, membership | (10) Autoscaler / planner |
|---|---|---|---|---|
| **omnia-infer** | Python, in the gateway: `ModelManager`, `Placement`, `IdleReaper`; 0.11 `LocalAgent` behind `NodeAgent` | Python `Worker` + `ProcessTree` (POSIX groups, Windows jobs), health wait; 0.13 plan: agent processes over HTTP/JSON long-poll | none (one host); 0.13 plan: leases and epochs over loopback | scale-out spare on saturation, idle reaper |
| **vLLM** | Python DP coordinator process (ZMQ XPUB/PULL, msgpack) [V7]; no etcd/NATS | Python `CoreEngineProcManager`, `APIServerProcessManager`/`RustFrontendProcessManager`; `ENGINE_CORE_DEAD` sentinel over ZMQ [V1] | DP handshake over ZMQ | none in core; production stack: KEDA/HPA [PS4] |
| production stack | **Go** operator, CRDs VLLMRuntime/VLLMRouter/CacheServer [PS3] | Kubernetes | **K8s API pod watch** [PS1] | KEDA ScaledObject [PS4] |
| **SGLang / SMG** | Python DP controller process (ZMQ) [S6]; SMG `grand_central` (Rust, gRPC) [SMG4] | Python launcher | sgl-router: static URLs or K8s EndpointSlices; SMG: K8s, Consul, file, Slurm, **SWIM gossip + CRDT** (gRPC) [S12][SMG4] | — |
| **Dynamo** | **Go** K8s operator (CRDs v1beta1) + Grove (gang scheduling) [D14][D12] | Python worker wrappers register endpoints with the Rust runtime [D19] | **etcd leases** (default) or K8s CRs + EndpointSlices; file/memory for dev [D4] | **Python** Planner (SLA) reading metrics; the operator reconciles [D15] |
| **llm-d** | K8s (LeaderWorkerSet, InferencePool) | Kubernetes | K8s watch of InferencePool + Pods; metrics scraped every 50 ms; Redis for cross-replica sync [LD1][LD10] | **KEDA on EPP Prometheus metrics** (WVA deprecated) [LD7] |
| **GIE** | **InferencePool CRD** (Go types → CRD OpenAPI) [GI4] | — | K8s watch | — |
| **KServe** | **Go** controller (InferenceService, LLMInferenceService v1alpha2) [K6] | Kubernetes; Go `localmodelnode` agent for the model cache (?) | K8s | Knative KPA, HPA or KEDA [K5] |
| **Ray Serve LLM** | **Python Controller actor** (asyncio), state checkpointed to the C++ GCS; LongPollHost pushes route tables [RY1][RY2] | **C++ raylet per node** (gRPC/protobuf) [RY10][RY11] | GCS; long-poll snapshot IDs per key [RY2] | in the Controller: ongoing requests ÷ target [RY14] |
| **TGI** | — | **Rust launcher** spawns shards on UDS [G4] | gRPC `ServiceDiscovery` rpc [G2] | — |
| **Triton** | C++ model repository, load/unload API (gRPC/HTTP) [TR1] | in-proc instances; Python stub processes [TR3] | — | — |
| **TensorRT-LLM** | Python disagg coordinator and metadata server [TL5] | MPI / Ray / RPC orchestrators [TL3] | metadata server (?) | `disagg_auto_scaling.py` (Python) |
| **Ollama** | Go scheduler [O2] | Go: `/health` polling; **Windows Job Object** kills runners with the parent [O3] | — | — |
| **LocalAI** | distributed: stateless frontends + PostgreSQL registry [LA5] | **Go watchdog** (busy/idle kill, LRU) + go-processmanager [LA3][LA2] | NATS, WebSocket tunnel or libp2p [LA5][LA6] | `min_replicas` (?) |
| **Xinference** | Python SupervisorActor [XI2] | Python WorkerActor: a sub-pool subprocess per model; heartbeats [XI3] | Xoscar heartbeats | — |
| **LMCache** | Python FastAPI coordinator (membership only) [LM3] | — | heartbeats to the coordinator | Go K8s operator, deprecated [LM7] |
| **Mooncake** | C++ Store master; HA by etcd leader election or K8s lease [MC3] | — | **etcd / Redis / HTTP metadata**, or P2P handshake [MC5] | — |
| **LiteLLM** | Postgres (keys, spend), Redis (counters, cooldowns) [LL3] | uvicorn/gunicorn workers; a separate job-role deployment | — | — (scale pods) [LL3] |
| **BentoML** | Yatai (Go, archived) / BentoCloud (closed) [B5] | **Circus** arbiter, one watcher per Service [B1] | — | platform |
| **llama.cpp server** | router process (C++) | children supervised over a **stdio line protocol**; LRU, `--models-max` [LC5] | — | — |
| **Envoy AI GW** | **Go controller** → Envoy Gateway → **xDS** (protobuf) [EA2][EA6] | Envoy | xDS (EDS) | — |
| llama-swap | Go, YAML config | Go: process groups (Unix), tree cleanup (Windows), `checkEndpoint` polling, TTL [LS1] | — | — |

### A.5 Operations: (11) model registry / download, (12) metrics, tracing, logging, (13) auth, rate limits, quotas, (14) config, (15) SDKs and bindings

| System | (11) Registry, download | (12) Metrics, tracing | (13) Auth, rate limit | (14) Config | (15) Bindings, SDKs |
|---|---|---|---|---|---|
| **omnia-infer** | pinned catalog (URL, size, sha256), per-engine venvs from locks; Python | Prometheus text `/metrics`, JSON-lines logs, request id end to end | sha256-hashed bearer tokens, scopes, lockout; no quotas yet | TOML `config.toml` + package catalog | stdlib-only vendored `omnia_infer.client` (Omnia) |
| **vLLM** | Python `ModelRegistry`, HF/ModelScope/RunAI streamer [V28] | `prometheus_client` (multiproc mode when N > 1), OTLP traces [V18] | `--api-key`, no rate limit [V26] | pydantic `VllmConfig` + YAML [V25] | **Rust frontend is a subprocess binary, not PyO3**; `vllm-proto` crate [V15] |
| **SGLang / SMG** | HF Hub | Prometheus + OTLP (Python); SMG: Rust exporters | SMG: JWT/OIDC, RBAC, multi-tenant rate limits (Rust) [SMG2] | CLI args | PyO3 (Rust server, radix tree); SMG: **PyO3 + maturin, Go via cgo** [SMG5] |
| **Dynamo** | Rust `hf-hub` + **ModelExpress** (Rust, gRPC, P2P weights over NIXL) [D13] | Rust prometheus + **OTLP** [D4] | Rust admission control; auth (?) | YAML, env | **PyO3 0.30 + maturin**, module `dynamo._core` [D7] |
| **llm-d / GIE** | — (KServe or users) | Go Prometheus `llm_d_epp_*`, OTel; **model server protocol** = required Prometheus gauges [GI3][LD10] | flow-control 429; fairness by header [LD4] | EndpointPickerConfig YAML; CRDs | — |
| **KServe** | **storage initializer** (Python init container: hf://, s3://, pvc://); LocalModelCache [K4] | Prometheus | Gateway / Istio | CRDs | Python SDK |
| **Ray Serve** | HF/S3 (?) | Ray metrics → Prometheus | — | Serve YAML/REST | Cython (`_raylet.pyx`), Java via JNI (?) [RY9] |
| **TGI / TEI** | hf-hub | Prometheus + OTLP | `--api-key` | CLI | — |
| **Triton** | model repository (one config per model, protobuf text) [TR2] | Prometheus | restricted features by header [TR7] | `config.pbtxt` | pybind11 in-proc API [TR6] |
| **TensorRT-LLM** | HF | — | — | YAML | **nanobind** to C++ [TL4] |
| **Ollama** | **Go OCI-like registry** (manifests + blobs, ranged downloads, ed25519-signed auth) [O9] | slog only; no Prometheus [O1] (?) | **none** on the local API | env vars, Modelfile [O8] | HTTP SDKs (Python, JS); cgo to MLX |
| **LocalAI** | backend gallery = **OCI images** (cosign); model gallery YAML [LA4] | Prometheus via the OTel exporter, OTLP traces | API keys, users, admission limiter | YAML | gRPC contract "in any language" [LA4] |
| **Xinference** | ModelScope/HF; built-in specs [XI1] | aioprometheus | OAuth2/JWT | — | Python |
| **LiteLLM** | — | `prometheus_client` multiproc dir; OTel [LL6] | virtual keys, budgets, TPM/RPM in **Redis** [LL2] | YAML + DB | **PyO3 bridge** to the Rust core; Prisma Rust query engine [LL4][LL7] |
| **llama.cpp server** | `-hf` cache | Prometheus `--metrics`, `/slots` [LC1] | `--api-key` | CLI | **ctypes** (llama-cpp-python) [LC8] |
| **Envoy AI GW** | — | **OTel GenAI semconv** metrics/spans | **Envoy ratelimit (Go + Redis), gRPC RLS**; usage charged after the response [EA4][EA5] | CRDs | — |
| llama-swap | — | JSON `/api/metrics/activity` | API keys | YAML + JSON Schema [LS1] | — |

---
## B. Patterns that recur

### B.1 What goes native, and what stays in Python

**Native (Rust, Go, C++, C)** shows up in four places, and only in these.

1. **The front door, and the router that sits in it.** These are many concurrent connections with
   per-request CPU work: TLS, JSON parsing, SSE framing, chat-template rendering and tokenization
   for prefix routing.
   - Rust: Dynamo's frontend and router [D2][D6]; SGLang's `sgl-router` and SMG [S12][SMG2];
     `vllm-project/router` [VR1]; the **opt-in Rust frontends of vLLM and SGLang** (both 2026)
     [V15][S11]; TGI's router [G3]; all of TEI [E5]; LiteLLM's new gateway [LL4].
   - Go or C++: Envoy + the Go EPP of llm-d and GIE [LD1]; Envoy AI Gateway's Go ext-proc [EA3];
     the Go semantic router [SR1].
   - C: HAProxy in front of Ray Serve [RY7].
   - Desktop single binaries: Ollama, LocalAI and llama-swap in Go, llama.cpp in C++ [O1][LA8][LS1][LC2].
2. **Bulk data movers**: Mooncake's transfer engine (C++) [MC1], NIXL (C++) [D11], LMCache's CUDA
   copy kernels [LM6], ggml-rpc (C++) [LC6].
3. **Kubernetes controllers**, in Go: Dynamo's operator and Grove, the production stack's operator,
   KServe's controller, Envoy Gateway, KEDA [D14][D12][PS3][K6][EA2].
4. **The batch loop of a non-Python engine**: llama.cpp, Triton core, TGI v3's queue, TEI.

**Python stays** in:
- **model code and the executor**: vLLM, SGLang, TRT-LLM (now PyTorch-based), TGI shards;
- **the engine scheduler and KV manager**: vLLM's and SGLang's are Python. TRT-LLM keeps the
  scheduler loop in Python and the managers in C++ through nanobind [TL4];
- **control logic**: Dynamo's Planner [D15], the Ray Serve Controller [RY1], the LMCache server and
  coordinator [LM1][LM3], the production-stack router [PS2], Xinference [XI2];
- **the composition root and supervisor**: Dynamo's frontend is *launched* from Python [D2]; vLLM's
  Python launcher supervises the Rust frontend as a subprocess [V15].

**Why, in the sources' own words:**
- **vLLM RFC #40846** [V17]:
  - "we have managed the inherent performance downsides of python… GIL… resorting to
    multiprocessing for CPU parallelism";
  - "the asyncio event loop can't keep up";
  - "A single Rust frontend matches or exceeds 32 Python api-server processes";
  - the multi-process API server is "the source of significant complexity".
- **SMG** [SMG2]: tokenizers are Rust underneath, "but the calls go through Python. That means the
  GIL"; the goal is "Pure Rust. No GIL. No single-threaded ceiling."
- **Dynamo** [D1][D17]: "Built in Rust for performance, Python for extensibility"; Python is kept
  for "rapid prototyping and effortless customization".
- **Ray** [RY7]: the Python proxy "becomes a bottleneck at high concurrency"; HAProxy gives 2.0×
  (unary) and 1.4× (streaming), and direct gRPC gives 1.5× and 2.4×.
- **LiteLLM** [LL5]: the Rust gateway's P99 overhead is about 0.7 ms against 257.7 ms for Python,
  with 21.8 MB against 329.5 MB peak memory.
- **Triton** [TR3], on processes rather than threads: "Because of GIL, it is not possible have
  multiple threads running in the same Python interpreter simultaneously".
- **BentoML** [B2]: "To avoid this and fully leverage multi-core CPUs, you can start multiple
  workers", but "each worker will load a copy of the model".

**The order things went native.** Every big engine first spread its Python front over processes:
- vLLM: `--api-server-count`, plus a separate EngineCore process [V19][V20];
- SGLang: TokenizerManager and DetokenizerManager in separate processes;
- TRT-LLM: postproc workers;
- LiteLLM: `--num_workers`.

Only when that ran out did each rewrite **the same tier** in Rust (2026). The process seam came
first, and the language change came later, through that same seam.

### B.2 How mixed-language systems draw the seam

| Seam style | Where it is used | What it buys | What it costs |
|---|---|---|---|
| **Process + gRPC/protobuf** | TGI router→shards (UDS) [G2]; TEI→Python backend [E6]; LocalAI core→backends [LA1]; SMG→SGLang token-in [SMG1]; vLLM router→Rust frontend (`vllm-proto`) [VR2]; LMCache connector→server [LM2]; Ray core [RY11]; Triton KServe v2 [TR1]; GIE ext-proc [GI2]; Envoy RLS [EA5]; Dynamo sidecars and ModelExpress [D8][D13] | the strongest language neutrality; codegen everywhere; schema evolution rules; streaming. LocalAI: "you can write your own backend in any language" [LA4] | `grpcio`, a native wheel, in every Python env; binary on the wire, so it needs grpcurl to debug; HTTP/2 |
| **Process + ZMQ + msgpack** | vLLM frontend↔EngineCore (`msgspec` structs) [V4]; vLLM/SGLang KV events [V12][S9]; Dynamo request plane (TCP + TwoPartCodec + msgpack) and event plane [D4][D18]; Mooncake Conductor [MC6] | very low overhead; zero-copy tensor frames; the Rust frontends of vLLM and Dynamo speak it from Rust (rmp-serde) [V15] | **no IDL**: vLLM's `array_like=True` structs are *positional*, so the Rust side must mirror Python field order by hand; pyzmq/libzmq native dep; hard to inspect |
| **Process + ZMQ/IPC + pickle** | SGLang tokenizer↔scheduler (default) [S13]; TRT-LLM proxy↔ranks (default) [TL2]; vLLM shm `MessageQueue` to workers [V8]; Ray actor arguments [RY9]; Xoscar [XO2] | zero schema work | **Python-only: cannot be rewritten in another language.** A security risk: vLLM moved to msgpack after pickle CVEs [V23]. TRT-LLM and SGLang now offer protobuf or msgspec options [TL7][S13] |
| **Process + HTTP/JSON on loopback** (reusing the public API) | Ollama→llama-server [O3]; llama.cpp router→children (+ stdio control) [LC5]; llama-swap [LS1]; production stack→vLLM pods [PS2]; llm-d P/D sidecar [LD6]; Xinference's token router; **omnia-infer today** | language-neutral **for free** (the engine already speaks it); curl-debuggable; crash isolation | one more JSON parse and copy per hop; SSE relay costs; no schema of its own beyond the public API |
| **Shared memory** | vLLM workers' ring buffer [V8]; Triton Python backend [TR3]; LMCache CUDA IPC [LM1]; vLLM multimodal cache (Rust port exists) [V15] | bulk data with no copy | platform-specific; needs a separate control channel |
| **In-process bindings** | PyO3: Dynamo `_core` [D7], SGLang's Rust server [S11], SMG [SMG5], LiteLLM bridge [LL4], HF tokenizers everywhere. nanobind: TRT-LLM, Mooncake [TL4][MC7]. pybind11: Triton [TR6]. cgo: Ollama MLX, SMG Go [O5][SMG5]. ctypes: llama-cpp-python [LC8] | no serialization; shared memory; one process | **shared fate**: a native crash takes Python down; a wheel per OS × Python (abi3 helps); GIL coupling; harder to test in isolation |

**The trade-off, seen in practice:**

- **Isolation wins at the engine boundary.**
  - Ollama put GPU discovery in "a short-lived Ollama subprocess so loading GGML and driver
    libraries cannot crash the main server process" [O6].
  - llama.cpp's router: "if one model crashes, others remain unaffected" [LC7].
  - LMCache moved to a separate process so "a cache-related issue does not crash the inference
    engine" [LM1].
  - Dynamo's sidecars aim to "isolate Dynamo and engine dependencies in separate processes" behind
    "public, versioned gRPC contracts … instead of importing private engine APIs" [D8].
  - Ollama itself went back to an unmodified `llama-server` subprocess to "more rapidly pick up new
    capabilities" [O4].
- **Bindings win where the hot loop is.** SGLang's Rust server runs as threads inside the scheduler
  process [S11]. Dynamo's Rust ingress calls the Python handler in-process [D7]. TRT-LLM keeps C++
  managers under a Python loop [TL4].
- **vLLM took the process route for its Rust frontend**: a binary shipped in the wheel, not PyO3
  [V15]. That kept the engine's ZMQ contract as the only seam.
- **llm-d tried cgo tokenizers, then a Python UDS sidecar, and settled on an HTTP render endpoint
  served by the engine** [LD5][LD9]. Embedding a second implementation of the chat template and
  tokenizer in another language was the part that hurt.

### B.3 The control-plane → data-plane route table: four reference designs

| Design | Mechanism | Notes for omnia-infer |
|---|---|---|
| **Ray Serve long-poll** [RY2] | The Controller embeds a `LongPollHost`. Each key holds a snapshot and a snapshot id. Clients send the ids they hold. The host answers at once if any id is stale; otherwise it waits up to a **random 30–60 s** (to avoid a herd) and returns `TIME_OUT`. Keys: `ROUTE_TABLE`, `DEPLOYMENT_TARGETS`, `DEPLOYMENT_CONFIG` … The proxy subscribes to the route table; each handle to its deployment's targets. | Needs no store, works on Windows, fits HTTP/JSON. Closest to the 0.13 long-poll design. |
| **Envoy xDS** [EA6] | Two independent choices: state-of-the-world or delta, and per-type streams or ADS. `version_info` + nonce; ACK/NACK, and the client keeps the old config on NACK. Make-before-break ordering. gRPC, REST-JSON polling, or files. | The industry's language-neutral, versioned route-table protocol. Borrow its versioning and ACK/NACK rules, not its transport. |
| **Kubernetes watch** | GIE, llm-d and the production stack watch pods and the InferencePool [GI4][PS1] | Cluster-only. |
| **Shared store** | Dynamo: etcd leases [D4]. LiteLLM and llm-d: Redis [LL3][LD10]. LocalAI: Postgres + NATS [LA5]. SMG: gossip + CRDT [SMG4] | Excluded on the desktop by omnia-infer's own rules. |

### B.4 Where Python stays, and why

- **Model code and kernels' Python glue.** Every engine keeps this in Python; it is the ecosystem.
- **Schedulers.** vLLM's and SGLang's schedulers are Python. Both hide the cost with process
  separation and IO threads that release the GIL [V6]. TRT-LLM is the counter-example: managers
  in C++, loop in Python [TL4].
- **Control loops and planners** run at a seconds scale: Dynamo Planner [D15], Ray Controller and
  autoscaler [RY1], LMCache coordinator [LM3]. No system rewrote these for speed. Their only native
  rewrites are Kubernetes controllers, done for ecosystem fit (Go).
- **Launchers and supervisors.** vLLM's launcher supervises its Rust frontend [V15]. Dynamo
  launches its Rust frontend from Python [D2]. The composition root stays in the language of the
  engines.

### B.5 Conformance is rare, but it is the only thing that makes "swap a component" real

- **GIE** has a conformance suite for gateways: Go tests that drive a real Gateway with a test EPP,
  steered by the header `test-epp-endpoint-selection`. Implementations submit report YAMLs that
  stay valid for three minor versions. EPP and model-server profiles are planned but not built
  [GI5][GI7]. Its **model server protocol** is just a list of required Prometheus gauge names
  [GI3]: a contract any engine meets by exporting them.
- **LocalAI** publishes `backend.proto` as the contract for backends "in any language" [LA4].
- **vLLM** publishes its proto as a crate (`vllm-proto`) so Rust routers build against it [V15].
- No system found ships golden vectors for its *internal* IPC. vLLM's and SGLang's msgpack seams
  are kept in sync only because both sides live in one repo.

### B.6 Tokenization placement: two answers

1. **Move it to the router, in Rust, and send token ids to the engine.** Dynamo, SMG, sgl-router
   and vllm-project/router do this [D9][SMG1][S12][VR2]. It requires a faithful Rust port of every
   chat template (minijinja) and tokenizer.
2. **Ask the engine to render.** llm-d calls vLLM's `/render` endpoint [LD5]. The engine stays the
   single source of truth for its own template. One extra hop is the price.

omnia-infer's D15 ("tokenisation stays in the engines") matches answer 2. It should stay that way
until a measured need appears (§C.5).

---
## C. Recommendations for omnia-infer

These rules apply throughout:
- the desktop stays zero-config: one process, no new port, no new native dependency;
- one maintainer;
- SOLID;
- the vendored Omnia client stays small and unchanged;
- no back-compat shims while the project is experimental.

**The idea in one line:** every seam is **data that crosses a process boundary, described by a
schema file in the repo, and proven by vectors any language can replay**. A Python object API
alone is not a seam. The language of a component is then a private choice.

### C.1 Components and their target boundaries

| # | Component (today's modules) | Boundary it should sit behind | Contract | Separate process? when? |
|---|---|---|---|---|
| 1 | **Public API** (`server/api`, `client/`) | HTTP | OpenAI-compatible + `/admin`, pinned by `docs/openapi.json` (snapshot test exists) + error-body goldens | already a process boundary |
| 2 | **Gateway data plane**: auth check, admission, router, relay (`server/api`, `server/services/inference.py`, `serving/replicas/pool.py`, `serving/routing/`) | an in-process `RouteTableSource` interface now; the process boundary later | `omnia.routing.v1`: route table snapshot + load updates + `ensure`, all published by the coordinator (§C.2) | **0.18**, only if `bench` triggers it (§C.5). Desktop: never |
| 3 | **Router** (`serving/routing/`, pure since 0.12, L13) | a pure function over data: `(RouteRequest, Candidate[], memory) → key, reason` | golden **decision vectors** + the chunk-hash spec (blake2b chain) | never on its own. It lives in whichever gateway implementation exists. A GIE EPP adapter is the only out-of-process form (1.x) |
| 4 | **Coordinator**: registry, placement, idle and scale policy, tokens and quotas (`ModelManager`, `Placement`, `IdleReaper`) | the agent protocol southbound; `routing.v1` northbound | `omnia.agent.v1`, `omnia.routing.v1` | becomes the "main" process at 0.18. **Stays Python for good**: control logic at a seconds scale, as Ray, Dynamo and LMCache keep theirs (§B.4) |
| 5 | **Node agent**: process supervisor, probes, gauge scraping, later installs (`inference/agents/host/`, `Worker`, `ProcessTree`, `devices/`) | process + `omnia.agent.v1` | the agent protocol, **plus the process contract**: argv, env, exit codes, signals | **0.13** (opt-in `--agents per-gpu`). The easiest component to rewrite in Go, because it is pure process plumbing. No speed reason to do it; packaging is the only reason |
| 6 | **Engine adapter**: argv build, options, sequence limit, gauges table (`inference/engines/*`) | stays Python, coordinator side; the *runtime* contract with an engine is HTTP | OpenAI HTTP + `/health` + gauges (Prometheus text or `/slots` JSON), as data (`EngineGauges`), + SIGTERM drain | engines are already processes |
| 7 | **Stdlib workers**: STT, TTS, images, embeddings (`workers/*`) | HTTP | the same engine contract; a small OpenAPI fragment for their routes | already processes. Each could be replaced by any binary that passes the engine suite |
| 8 | **Installer and artifact store** (`inference/install/*`) | agent commands `fetch`/`prepare` + job events (0.14) | `omnia.agent.v1` additions; the pinned catalog schema (URL, size, sha256) | runs inside the agent |
| 9 | **KV index** (0.17) | consumes normalised KV events relayed by agents | `omnia.kv.v1` (BlockStored, BlockRemoved, AllCleared; block size; chained hashes) | in the gateway process |
| 10 | **Tokenizer / renderer** (only for precise prefix routing) | the engine's own render endpoint (llm-d style) or HF `tokenizers` in-process | vectors: (model, messages) → token ids | no. Native only as part of a native gateway |
| 11 | **Telemetry** | Prometheus text, JSON-lines logs, optional OTLP | already standard formats | — |
| 12 | **Config** | `config.toml` is read **only by the coordinator**; the data plane gets its settings (routing profiles, queue sizes) *inside the route table* | `routing.v1` carries the profile | so a Rust or Go gateway never parses TOML or learns its keys |
| 13 | **Bench and fake engine** | CLI + HTTP | results JSON (schema checked in); a shippable `fake-engine` command | process. Needed by every conformance suite |

**When processes appear:**
- 0.13: agents, opt-in.
- 0.18: gateway workers, gated by `bench`.
- Nothing else. The desktop stays one process at every milestone.

### C.2 The contract format

There are three boundaries to decide:
- **the agent protocol** (0.13): control, about 1 Hz per agent, tens of agents;
- **the gateway↔coordinator route table**: snapshot plus load updates, up to about 10 Hz;
- **the engine adapter**: per request, data plane.

Scores out of 5, against the four criteria:

| Criterion | protobuf + gRPC | **protobuf as IDL + proto3-JSON over HTTP/1.1** (Connect-style unary) | JSON Schema + HTTP/JSON | msgpack + ZMQ |
|---|---|---|---|---|
| Desktop: no native deps, Windows | 2: `grpcio` is a large compiled wheel in every env; HTTP/2 | **5**: stdlib `json` + `httpx`, which the codebase already has; no protobuf runtime needed in Python | 5 | 2: pyzmq/libzmq; msgspec is compiled |
| Debuggability | 2: binary; needs grpcurl and reflection | **5**: curl + jq; Connect unary is plain `POST` JSON [P2] | 5 | 1 |
| Rust/Go codegen | 5: prost/tonic, protoc-gen-go | **5**: the same generators, plus proto3-JSON codecs: Go `protojson` (`UseProtoNames`, `DiscardUnknown` [P4]), Rust `pbjson` (`preserve_proto_field_names`, `ignore_unknown_fields` [P5]); `connect-go` clients work unchanged | 3: typify (Rust) and go-jsonschema exist but handle `oneOf`/unions poorly [P6][P7] | 1: hand-written; positional structs (vLLM) |
| Versioning | 5: field numbers; `buf breaking` | **5**: `buf breaking` with the **WIRE_JSON** rule set, which guards exactly the JSON encoding [P3] | 2: no standard diff for plain JSON Schema (oasdiff covers OpenAPI only [P8]) | 1 |

**Recommendation: protobuf (proto3) as the IDL, proto3-JSON over HTTP/1.1 as the wire, and no gRPC
runtime.** This applies to the agent protocol and the route table. The engine adapter keeps the
OpenAI HTTP API plus Prometheus text, which are external standards. Its own extras (worker routes,
gauges formats) are pinned by an OpenAPI fragment and vectors, not by protobuf.

Why this over JSON Schema:
- it is the IDL that every mixed-language serving seam in §B.2 already uses: TGI, TEI, LocalAI,
  SMG, vLLM's Rust router, LMCache, Ray, Triton, GIE ext-proc;
- it gives first-class Rust and Go types, and a breaking-change checker that knows about JSON;
- the wire stays JSON, so nothing native reaches the desktop and curl keeps working.

**How Python keeps its frozen dataclasses** (no generated Python, no `protobuf` package at runtime):
- The `.proto` files are the source of truth.
- `buf build` writes a **descriptor set as JSON**, which is checked in.
- A stdlib test reads that JSON and checks every wire dataclass against its message: field names,
  scalar types, `repeated`, `map`, `optional`, enum value names, oneofs.
- The existing `client.codec.Codec` keeps encoding and decoding. Its rules already match proto3:
  unknown keys are ignored and a missing key means the default.
- `buf` is a dev and CI tool only: one Go binary, with `bufbuild/buf-action` in CI. It runs on
  Windows too. The desktop never sees it.

**Wire rules** (proto3-JSON, restricted to a portable subset that the vectors enforce):

1. **Field names**: emit the proto field names in snake_case. Proto3-JSON parsers must accept both
   these and lowerCamelCase [P1]. Go and Rust peers are configured to emit proto names
   (`UseProtoNames`, `preserve_proto_field_names`).
2. **Unknown fields and enum names are ignored** by every reader (`DiscardUnknown`,
   `ignore_unknown_fields`, `ignore_unknown_enum_variants`). This is the existing ADR-010 rule.
3. **No 64-bit integers.** Proto3-JSON writes int64 as *strings* [P1]. Use `uint32`/`int32`, or
   `double` for quantities.
4. **Enums are strings on the wire**: the proto value names, e.g. `REPLICA_STATE_READY`. Every enum
   has `*_UNSPECIFIED = 0`, read as "unknown".
5. **Every default is the zero value.** Proto3 has no custom defaults, and a peer that omits zero
   fields (Go with `omitempty`, any proto3 writer) must not flip meaning.
6. **Unknown versus zero.** Where they must differ, use `optional` (field presence). Writers omit
   absent fields; readers accept `null` as absent [P1].
7. **Floats are finite.** Encode with `json.dumps(..., allow_nan=False)`. Python's default `NaN` is
   not valid JSON.
8. **Units are in the names**: `_mib`, `_seconds`, `_fraction` (0..1), `_pct` (0..100). Durations
   are relative seconds (`double`). **No wall-clock timestamps cross the wire**; the doc already
   says so.
9. **Unions are `oneof`** with exactly one member set. No "first member that decodes"; that is
   `Codec._decode_union`'s Python-only behaviour.
10. **Secrets** (argv `--api-key`, env) are marked `[debug_redact = true]` in the proto (?) and are
    never logged.
11. **Errors** use the Connect error shape: `{"code": "unauthenticated", "message": "..."}` with the
    Connect status map (401, 400, 404, 503 …) [P2].

**Paths and versions:**
- Connect unary paths: `POST /omnia.agent.v1.AgentControl/Register`, `…/Report`,
  `…/PollCommands`, with `Content-Type: application/json`.
- The version lives **in the package name, and so in the path**. A v2 is a new package served
  beside v1 for one release.
- `buf breaking --against '.git#branch=main'` (WIRE_JSON) blocks accidental breaks.
- An unknown version is an unknown path: 404, and the agent exits 2.

**Migration path:**
- (0.13) Agent protocol v1 as above, JSON only.
- (0.15) `omnia.routing.v1` in the same style; in-process at first, the wire comes at 0.18.
- (1.0) Freeze the v1 packages; `buf breaking` becomes blocking.
- (later, only if message rates demand it, e.g. hundreds of agents or load updates above 100 Hz)
  serve the *same* procedures with `application/proto`, or plain gRPC, from a non-desktop
  deployment. The schema does not change. Connect serves both encodings on the same paths [P2].
- Never add msgpack or ZMQ. They are justified only inside an engine, for tensors, and omnia-infer
  does not write engines (non-goal).

**A sketch of `contracts/omnia/agent/v1/agent.proto`** (the 0.13 plan's messages, reshaped by the
rules above):

```proto
syntax = "proto3";
package omnia.agent.v1;

service AgentControl {                       // agent dials; coordinator serves (D2)
  rpc Register(Registration) returns (Lease);
  rpc Report(Report) returns (Beat);         // the one ordered stream: events, then snapshot
  rpc PollCommands(CommandPoll) returns (CommandBatch);   // long-poll, at-least-once
}

message Device {
  string backend = 1;  uint32 index = 2;  string name = 3;
  uint32 memory_total_mib = 4;  uint32 memory_used_mib = 5;  uint32 utilization_pct = 6;
  bool has_compute_apps = 7;  map<string, string> env = 8;  bool exclusive = 9;
  bool owners_known = 10;  uint32 own_apps = 11;  uint32 foreign_apps = 12;
}
enum EligibilityCode { ELIGIBILITY_CODE_UNSPECIFIED = 0; ELIGIBILITY_CODE_OFF = 1;
  ELIGIBILITY_CODE_UNSEEN = 2; ELIGIBILITY_CODE_IDLE = 3; ELIGIBILITY_CODE_OURS = 4;
  ELIGIBILITY_CODE_FOREIGN = 5; }
message Eligibility { bool eligible = 1; EligibilityCode code = 2; string detail = 3; }
message DeviceReport { Device device = 1; Eligibility eligibility = 2; }
message SliceReport { string name = 1; repeated DeviceReport devices = 2; }

enum ReplicaState { REPLICA_STATE_UNSPECIFIED = 0; REPLICA_STATE_STARTING = 1;
  REPLICA_STATE_READY = 2; REPLICA_STATE_DRAINING = 3; REPLICA_STATE_STOPPED = 4; }
message ReplicaReport { string replica_id = 1; string model = 2; ReplicaState state = 3;
  Device device = 4; double offload_fraction = 5; uint32 port = 6; double idle_seconds = 7;
  uint32 generation = 8; uint32 pid = 9; }
message EngineLoad { optional uint32 requests_running = 1; optional uint32 requests_waiting = 2;
  optional double kv_usage_fraction = 3; }            // absent = unknown, never 0
message ReplicaLoad { string replica_id = 1; string model = 2; EngineLoad load = 3; }
message Snapshot { repeated SliceReport slices = 1; repeated ReplicaReport replicas = 2;
  repeated ReplicaLoad loads = 3; }

message Registration { string agent_id = 1; string agent_version = 2; uint32 pid = 3;
  Snapshot snapshot = 4; }                            // no protocol field: the path is the version
message Lease { uint32 epoch = 1; double lease_seconds = 2; double heartbeat_seconds = 3;
  double poll_seconds = 4; }

enum EventKind { EVENT_KIND_UNSPECIFIED = 0; EVENT_KIND_SPAWNED = 1; EVENT_KIND_READY = 2;
  EVENT_KIND_FAILED = 3; EVENT_KIND_STOPPED = 4; }
enum ReasonCode { REASON_CODE_UNSPECIFIED = 0; REASON_CODE_INSUFFICIENT_MEMORY = 1;
  REASON_CODE_IN_USE_BY_ANOTHER_USER = 2; REASON_CODE_START_FAILED = 3;
  REASON_CODE_UNKNOWN_REPLICA = 4; REASON_CODE_INVALID_LAUNCH = 5; }
message AgentEvent { EventKind kind = 1; string replica_id = 2; uint32 generation = 3;
  uint32 pid = 4; ReasonCode reason_code = 5; string detail = 6; }
message Report { string agent_id = 1; uint32 epoch = 2; repeated AgentEvent events = 3;
  Snapshot snapshot = 4; }
message Beat { bool reregister = 1; }                 // was Beat.ok = True: a non-zero default

enum GaugeFormat { GAUGE_FORMAT_UNSPECIFIED = 0; GAUGE_FORMAT_PROMETHEUS = 1;
  GAUGE_FORMAT_SLOTS = 2; }
message EngineGauges { string path = 1; GaugeFormat format = 2; repeated string running = 3;
  repeated string waiting = 4; repeated string kv_usage = 5; }
message WorkerLaunch {
  repeated string argv = 1 [debug_redact = true];    // ${placeholders} resolved by the agent (0.14)
  map<string, string> env = 2 [debug_redact = true];
  string health_path = 3;                             // required: empty = INVALID_LAUNCH
  double ready_timeout_seconds = 4;                   // required: 0 = INVALID_LAUNCH
  repeated string library_dirs = 5;  uint32 device_mib = 6;  EngineGauges gauges = 7; }
message LoadOrder { string replica_id = 1; Device device = 2; double offload_fraction = 3;
  string model = 4; uint32 generation = 5; uint32 port = 6; }
message PlaceCommand { LoadOrder order = 1; WorkerLaunch launch = 2; }
message UnloadCommand { string replica_id = 1; uint32 generation = 2; string reason = 3; }
message Command { uint32 command_id = 1;
  oneof body { PlaceCommand place = 2; UnloadCommand unload = 3; } }
message CommandPoll { string agent_id = 1; uint32 epoch = 2; uint32 acked = 3; }
message CommandBatch { repeated Command commands = 1; bool reregister = 2; }
```

**A sketch of `omnia.routing.v1`** (0.15). It is a state-of-the-world snapshot with a version, in
the style of Ray's long-poll and xDS:

```proto
service RouteTable {
  rpc Watch(WatchRequest) returns (RouteTableSnapshot);  // long-poll: returns when version > known
  rpc Ensure(EnsureRequest) returns (EnsureReply);       // "place one replica of this model"
  rpc ReportLoad(GatewayLoad) returns (Ack);             // each gateway's own counts (D11), merged
}
message WatchRequest { uint32 known_version = 1; string gateway_id = 2; }
message RouteTableSnapshot { uint32 version = 1; repeated ModelRoutes models = 2;
  repeated ReplicaLoad loads = 3; }
message ModelRoutes { string model = 1; string mode = 2; RoutingProfile profile = 3;
  uint32 sequence_limit = 4; uint32 queue_depth = 5; double load_wait_seconds = 6;
  repeated Replica replicas = 7; bool draining = 8; }
message Replica { string key = 1;  /* replica_id/generation */  string base_url = 2;
  ReplicaState state = 3; string device_kind = 4; string role = 5; string engine = 6; }
```

The route table carries what the gateway needs and nothing it does not:
- addresses;
- states;
- the routing profile (filters, scorers, weights, saturation mode);
- admission limits;
- merged load.

### C.3 What to change in the 0.13 plan before coding starts

All changes are additive to the plan's structure. Nothing changes for the desktop.

1. **Schema files checked in.**
   - New repo-root `contracts/` (not package data):
     - `contracts/omnia/agent/v1/agent.proto`, with `buf.yaml` (lint `STANDARD`, breaking
       `WIRE_JSON`);
     - `contracts/omnia/agent/v1/agent.descriptor.json` (from `buf build`).
   - The plan's `inference/agents/protocol.py` stays, but its docstring names the proto as the
     source of truth.
   - `AgentPaths` become the Connect paths. `PROTOCOL_VERSION` and `Registration.protocol` are
     removed (the version is in the path). The plan's "409 → exit 2" becomes "404/401 → exit 2".
2. **Verified types, not generated ones.**
   - New `tests/contracts/test_agent_schema.py` (stdlib only) maps every wire dataclass to its
     message and checks field names, types, cardinality, optional, enum names and oneofs against
     the descriptor JSON.
   - A second check fails if any wire dataclass default is not its type's zero value, `None`, or
     an empty collection.
   - CI job (Linux only): `buf lint`, `buf breaking --against main`, and "the descriptor JSON is up
     to date".
3. **No Python-only types.** Edits to the planned messages:
   - `Beat.ok=True` → `Beat.reregister=False`.
   - `Command(kind, Optional order, Optional launch, …)` → `Command(command_id, place: Optional[PlaceCommand], unload: Optional[UnloadCommand])`,
     with an exactly-one check. The handler dict is keyed by which member is set.
   - `CommandKind`, `EventKind`, `ReplicaState`, `ReasonCode`, `EligibilityCode` and `GaugeFormat`
     enum values become the proto names (`REPLICA_STATE_READY` …). Checked on 2026-12-09: no
     agent enum reaches a public body. `/admin/machine` shows only the eligibility *text*
     (`client/schemas/admin/machine.py`: `eligibility: str`), which stays as
     `Eligibility.detail`.
   - Reason codes become an enum; `Eligibility` gains `code`.
   - Renames: `offload` → `offload_fraction`, `kv_usage` → `kv_usage_fraction`.
   - `Device.env` (a tuple of pairs) → a `Mapping[str, str]`.
   - `WorkerLaunch.health_path` and `ready_timeout_seconds` are required on the wire; the agent
     refuses a launch with `REASON_CODE_INVALID_LAUNCH` when they are empty or 0.
   - `command_id`, `epoch`, `generation` and `pid` are `uint32` (Windows pids are DWORD).
   - The wire encoder uses `allow_nan=False`.
   - No `bytes`; no pickle anywhere; no `datetime`.
4. **Conformance vectors** in `contracts/conformance/agent/v1/`:
   - `messages/<Message>.json`: canonical encodings;
   - `tolerant/*.json`: inputs a reader must accept (unknown fields, unknown enum names,
     lowerCamelCase names, `null`, omitted zero values) with the expected decoded canonical form;
   - `invalid/*.json`: inputs a reader must reject (two oneof members, a missing required launch
     field);
   - `scenarios/*.jsonl`: scripted exchanges, one JSON line per HTTP call with the expected reply
     or a predicate. Scenarios:
     - register → lease;
     - stale-epoch report → `reregister`;
     - duplicate `command_id` skipped;
     - `place` idempotent on `(replica_id, generation)`;
     - event for an unknown generation ignored;
     - lease expiry under a fake clock;
     - bad secret → 401;
     - unknown version path → 404.

     The coordinator-side scenarios run against `AgentControl` + `AgentDirectory`. The agent side
     runs through `AgentRuntime` with a recording link.
5. **Golden-file test.** New `tests/contracts/test_agent_golden.py`:
   - one canonical instance per message encodes to exactly its `messages/*.json` (sorted keys,
     zero fields omitted, after normalisation);
   - decoding each golden gives the instance back;
   - each tolerant input decodes to its expected form;
   - regenerate with `OMNIA_INFER_UPDATE_GOLDEN=1`, with the diff reviewed in the PR.
6. **Versioned endpoints.**
   - `/omnia.agent.v1.AgentControl/{Register,Report,PollCommands}`.
   - The control app answers unknown paths with a Connect `not_found` body.
   - The `Lease` keeps the timing values server-owned, as planned.
7. **The process contract** in `contracts/omnia/agent/v1/PROCESS.md`, the one non-proto file. It
   covers:
   - argv: `agent --coordinator URL --agent-id ID --slice NAME [--device N]...`;
   - env: `OMNIA_INFER_AGENT_SECRET`, read and removed;
   - exit codes: 0 stopped or orphaned, 2 refused;
   - signals: SIGTERM, or CTRL_BREAK on Windows, means unload all and exit 0;
   - three leases with no contact means unload all and exit 0;
   - engines must die with the agent: a POSIX group, or a Windows job nested inside the agent's.
8. **The swap hook.** `AgentFleet` takes `command_line` already (plan signature). Expose it as a
   hidden environment variable, `OMNIA_INFER_AGENT_COMMAND` (a JSON argv prefix, default
   `[sys.executable, "-m", "omnia_infer"]`). A non-Python agent can then be dropped in without a
   code change. It is test-only and documented in CONTRIBUTING, not in the user guides.
9. **A test-mode device fixture in the contract.** The agent accepts `--fake-devices <json file>`,
   a list of `Device` in proto-JSON, so the conformance harness can drive any implementation
   without a GPU. The plan's `tests/fakes/agent_node.py` already does this in-process; the flag
   makes it a contract.
10. **The fake engine becomes a command**: `omnia-infer fake-engine --port … --tokens-per-s …`,
    from `tests/fakes/engine.py`'s `FakeEngineServer`. A Go agent's conformance run then launches
    real engine processes without Python test code.

Effort, roughly:
- about 400 lines of proto + vectors;
- about 300 lines of tests;
- one CI job;
- a few renames.

Nothing changes in the hot path or in `serve` with no flags.

### C.4 A "swap test" for each boundary

Each suite is one command, so a non-Python implementation is judged by the same rules as the
Python one. The Python implementation must pass its own suite in CI first.

| Boundary | Command | What it drives | What it checks |
|---|---|---|---|
| **Agent (agent side)** | `omnia-infer conformance agent --exec "<argv prefix>"` | spawns the candidate with the PROCESS.md argv and env, `--fake-devices`, and a coordinator simulator on loopback that plays `scenarios/*.jsonl`. Engines are `omnia-infer fake-engine` | register carries a snapshot that validates; heartbeats within `heartbeat_seconds` ± 50%; `place` → `SPAWNED{pid}` before `READY`, on the ordered port; the re-check refuses an ineligible device or one short of `device_mib` (`INSUFFICIENT_MEMORY`); duplicate `command_id` skipped; `unload` → `STOPPED` and the engine pid gone; `reregister` → re-register with the new epoch; bad secret → exit 2; 404 → exit 2; SIGTERM → engines gone, exit 0; coordinator gone 3 leases → exit 0; unknown fields and enum names tolerated |
| **Agent (coordinator side)** | `omnia-infer conformance coordinator --url …` | an agent simulator that registers, reports and polls | lease and epoch rules; `UNLOAD` for replicas reported on re-registration; stale epoch → `reregister`; command redelivery until acked |
| **Route table (gateway side)** | `omnia-infer conformance gateway --exec …` | a coordinator simulator publishing `RouteTableSnapshot`s; fake engines; an HTTP client | routes only to `READY` replicas of the current version; ignores an older version; a replica removed → no new requests to it; none ready → `Ensure` called, then a request waits ≤ `load_wait_seconds`, else 503 `model_not_ready` + `Retry-After`; SSE relayed byte for byte; a client disconnect cancels upstream; error bodies equal the public goldens |
| **Router decisions** (pure) | vectors in `contracts/conformance/routing/v1/` | — | `request/*.json`: a body + headers → chunk hashes and session digest (blake2b chain, 512 characters, at most 64 chunks, 1 MiB cap); `decision/*.json`: candidates + memory + profile → key + reason. Any port must match bit for bit |
| **Engine adapter** | `omnia-infer conformance engine --exec "<launch argv>"` | launches the candidate engine or worker on a port | `/health` is 200 only when it can serve; it serves its name on `/v1/models`; a stream yields SSE and `[DONE]`; a client abort frees its slot (gauges `running` drops); SIGTERM drains in-flight requests within the timeout, then exits; gauges parse with `vectors/gauges/*` (a Prometheus or `/slots` body → `EngineLoad`) |
| **Public API** | existing `test_openapi_snapshot.py` + new `contracts/conformance/public/errors/*.json` | — | status, `Retry-After` and body for `queue_full` (503 and 429-saturated), `model_not_ready`, `engine_busy`, `gpu_unavailable`, auth failures |

A **minimal Go agent** (about 300 lines, CI-only, never shipped) that passes the agent suite would
be the 1.0 proof that the contract really is language-neutral (§C.6).

### C.5 Concurrency policy

1. **One asyncio event loop per process on the hot path. No threads there.** Every request-path
   step (parse, auth, route, admit, relay) must be bounded, synchronous CPU work. The 0.12 router
   already is: `route()` has no await, the body parse is capped at 1 MiB, and hashing is
   microseconds.
2. **Threads only for blocking calls into native code or the OS, off the hot path.** Examples:
   `asyncio.to_thread` for probes, `nvidia-smi`, file I/O, sha256 of weights. `hashlib` releases
   the GIL on large buffers. **Never use a thread for CPU-bound Python bytecode.**
3. **CPU-bound Python work goes to processes.** Today that is image and audio decoding in workers
   (already engine processes) and installs. Later it may be prompt rendering and tokenization for
   precise routing. Use a `ProcessPoolExecutor` with `spawn` (Windows-safe) only when `bench`
   shows the cost; until then, ask the engine to render (§B.6).
4. **Free-threaded Python** (3.14t, "supported" under PEP 779 [P10]) is a watch item, not a basis.
   Engines' wheels, uvicorn and httpx would all have to be free-thread clean first. Revisit at 1.x.
5. **The multi-process gateway milestone (0.18, gated).**
   - Shape:
     - one **coordinator process**, which is today's process minus the HTTP data plane. It owns
       the registry, placement, agents, tokens and quotas, and it publishes `routing.v1`;
     - **N gateway workers**, stateless except for soft per-worker state (in-flight counts,
       affinity memory, rate-limit token slices).
   - Socket: the parent binds and hands the socket to each worker. uvicorn's own multi-process
     supervisor does this on every OS, including Windows (sockets shared through `multiprocessing`
     / `socket.share`) [P11][P12]. This avoids `SO_REUSEPORT`, which Windows lacks.
   - Workers subscribe to the route table by long-poll, the Ray Serve way [RY2]. They report their
     own load counts every 100–250 ms; the coordinator merges them into the next snapshot.
     Admission and doors read `ModelRoutes.draining`. Quotas are token-bucket slices leased from
     the coordinator.
   - The desktop and `serve` with no flags: N = 1 **and** the coordinator in the same process,
     exactly today's shape. `serve --gateways N` is the opt-in.
   - Reference points:
     - Ray Serve: a Controller + one Proxy per node [RY1];
     - vLLM: `--api-server-count`, now superseded by its Rust frontend [V17];
     - LiteLLM: N workers + Redis [LL3].
6. **Candidates for a native rewrite, and the measurement that triggers each.** Every trigger comes
   from `bench` against `omnia-infer fake-engine`, which has zero model time and a configurable
   tokens per second, so only gateway overhead is measured:
   - **Gateway data plane** (Rust axum/hyper or Go).
     - Measure: req/s per core, SSE chunks/s per core, gateway-added TTFT p50/p99, and RSS per
       worker, at 1, 4 and 16× the expected concurrency.
     - Trigger: at 0.18 with N ≤ 4 workers, either the server's target load cannot be met, or
       gateway-added p99 TTFT exceeds 10 ms or 5% of the model's TTFT, whichever is larger.
     - Desktop: never.
     - Reference numbers: LiteLLM 0.7 ms vs 257.7 ms P99 overhead [LL5]; vLLM, 1 Rust ≥ 32 Python
       processes [V17].
     - What the rewrite must replace: the `routing.v1` client, the router vectors, the error
       goldens and the gateway suite. Nothing else.
   - **Tokenizer and renderer for prefix hashing** (0.17).
     - First choice: the engine's render endpoint, or HF `tokenizers`, which is already Rust,
       in-process.
     - Trigger: tokenization p99 above 1 ms per request, or above 20% of gateway CPU.
     - Then: a process pool. Native only together with a native gateway.
   - **KV index** (0.17).
     - Trigger: KV event ingest above about 50 000 blocks/s, or index memory above budget.
     - Then: consider llm-d's Go indexer design [LD5] behind the same `kv.v1` events.
   - **Agent.** No speed trigger. A Go rewrite is only for packaging (a static binary on a node
     without Python), and that node needs Python for vLLM anyway.
   - **Coordinator.** Never.
7. **`bench` gains what the triggers need.** A `--overhead` preset against `fake-engine`, and
   process CPU from a new `omnia_infer_process_cpu_seconds_total` (stdlib `time.process_time()`).
   That is an additive metric family, so `/metrics` stays bounded.

### C.6 Roadmap edits (§7 of the design doc)

| Milestone | Change | Exit criteria (added or changed) |
|---|---|---|
| **0.12 Router pipeline** (in progress) | Add `contracts/conformance/routing/v1/` request and decision vectors, generated from the pure router's own tests | the vectors replay bit for bit in a stdlib test |
| **0.13 Agents on localhost** | Add §C.3 items 1–10: `contracts/`, `agent.proto` + descriptor, verified dataclasses, vectors, goldens, Connect paths, PROCESS.md, the agent-command hook, `--fake-devices`, `fake-engine` | the existing exit criterion, **plus**: the agent suite passes against the Python agent **run as an external process through `OMNIA_INFER_AGENT_COMMAND`**, on Linux, macOS and Windows CI; `buf lint` and `buf breaking` pass |
| **0.14 Remote agents** | Host-neutral launch specs (`${engine_env}`, `${models_dir}` placeholders resolved by the agent); `fetch`/`prepare` commands + job events as **additive** v1 fields; the engine conformance suite + gauge vectors | a remote agent serves the catalog; `buf breaking` shows no break from 0.13; every shipped engine and stdlib worker passes the engine suite |
| **0.15 Route-table seam** (new) | `omnia.routing.v1`; the gateway reads only a `RouteTableSource` (in-process implementation); routing profiles and admission limits travel in the table; `bench --overhead` with baseline numbers recorded in the doc | a layer test: the gateway imports nothing from the coordinator; gateway tests run against recorded snapshots; the desktop `/metrics` and OpenAPI are byte-equal |
| **0.16 Tenancy** (was 0.15) | Quotas owned by the coordinator, handed to gateways as token-bucket leases (designed for N gateways from day one) | as before, plus: the same quota holds when two gateway instances share it in a test |
| **0.17 Cache-aware** (was 0.16) | `omnia.kv.v1` normalised KV events relayed by agents; render/tokenizer vectors; tokenization cost in `bench` | as before, plus: KV-event vectors replay; tokenizer cost measured against the §C.5 trigger |
| **0.18 Gateway workers** (new, gated) | `serve --gateways N`: a coordinator process + N gateway processes on one shared socket, long-poll route table, merged load | **built only if** the §C.5 trigger fires on a real server; then near-linear `bench --overhead` scaling to N = 4, p50 unchanged at N = 1, a killed gateway worker loses only its in-flight requests, the desktop is unchanged |
| **1.0 Cluster** | Freeze `agent.v1`, `routing.v1`, `kv.v1`; `buf breaking` blocking; conformance suites documented in CONTRIBUTING | as before, **plus**: a minimal Go agent (CI-only) passes the agent suite |
| **1.x Specialise** | Add: a native data-plane spike (Rust or Go gateway behind `routing.v1`), only if the 0.18 numbers call for it. The GIE endpoint-picker adapter speaks Envoy ext-proc (protobuf/gRPC): an optional extra, never on the desktop | the native gateway passes the gateway suite and beats N Python workers on `bench --overhead` |

Also edit D10 ("HTTP + JSON first, gRPC later") to read: *"protobuf IDL, proto3-JSON on the wire
first; binary proto or gRPC on the same schema later, if rates demand it"*. Add a D16: *"Every seam
is a schema in `contracts/` plus conformance vectors; a Python object API is never a seam."*

---
## D. System by system: a request's journey

### How the diagrams are drawn

The systems come in the matrix's order, with omnia-infer first as the reference. Each diagram
follows **one typical request**:
- for an LLM server or gateway: a streamed `/v1/chat/completions`;
- for LMCache and Mooncake: one KV fetch;
- for LiteLLM: one proxied chat;
- for BentoML: one service call;
- for TEI: one embeddings call.

The conventions are the same in every diagram:
- **Nodes**: the component's name, then its language and concurrency model.
- **Solid arrows** are the data path, labelled `channel · what flows`.
- **Dotted arrows** are control, discovery, metrics or storage.
- The **last arrow back to the client** is what the client receives.

Facts carry the source tags of §A. "(?)" marks what is unconfirmed.

### D.1 omnia-infer (0.11, with the 0.12 router)

```mermaid
flowchart LR
    c["Client<br/>Omnia or any OpenAI SDK"]
    tel["TelemetryMiddleware<br/>Python · asyncio, one process"]
    guard["AccessGuard + policy<br/>Python · asyncio"]
    svc["InferenceService + ModelResolver<br/>Python · asyncio"]
    pool["WorkerPool + Router 0.12<br/>Python · asyncio, no await in route()"]
    q["RequestQueue<br/>Python · asyncio"]
    w["Worker.send + StreamRelay<br/>Python · asyncio, httpx"]
    eng["Engine subprocess<br/>llama-server C++ threads · vLLM Python processes · stdlib worker threads"]
    pl["Placement + LocalAgent<br/>Python · asyncio"]
    reap["IdleReaper<br/>Python · asyncio task"]
    c -->|"HTTP POST · JSON chat request, Bearer token, X-Omnia-Mode"| tel
    tel -->|"in-process · request id attached"| guard
    guard -->|"in-process · authorised request, body under cap"| svc
    svc -->|"in-process · ModelRef = model id + cpu or gpu"| pool
    pool -->|"in-process · chosen replica key"| q
    q -->|"in-process · admitted slot"| w
    w -->|"HTTP on 127.0.0.1 · JSON body, model renamed, X-Request-Id"| eng
    eng -->|"HTTP SSE · data: chunk lines"| w
    w -->|"SSE stream of text deltas, then [DONE]"| c
    pool -.->|"cold start: seat request"| pl
    pl -.->|"spawn via ProcessTree, wait for /health"| eng
    reap -.->|"stop if idle"| eng
```

1. **TelemetryMiddleware** (`server/api/telemetry.py`). It takes the request and outputs the same
   request with a request id: the client's `X-Request-Id` if valid, else a new one. After the
   response it counts the request under its route template and writes one access line.
2. **AccessGuard and policy** (`server/api/policy`). It takes the bearer token and outputs either
   an authorised request or a refusal. It checks the sha256-hashed token, the scope table
   (`use`/`admin`), the wrong-token lockout and the body cap.
3. **InferenceService + ModelResolver.** They take the body's `model` and the `X-Omnia-Mode` header
   and output a `ModelRef`. Without a header, the mode is the one already loaded, else GPU where
   installed, else CPU. The header never reaches the engine.
4. **ModelManager → WorkerPool.** It takes the ref and outputs a replica.
   - 0.11: the least-loaded running replica.
   - 0.12, when `max > 1`: `Router.read` hashes the prompt into chained 512-character chunks plus a
     session digest. The filters (`free_slot`, `balanced`) then the weighted scorers (prefix,
     session, load) and the picker give a key.
   - With no running replica, the cold-start path asks `Placement` for a seat. `LocalAgent` and
     `Worker` spawn the engine through `ProcessTree` (a POSIX group or a Windows job) and wait for
     `/health`.
5. **RequestQueue.** It takes the replica and outputs an admitted slot, up to the engine's own
   sequence limit, after a FIFO wait. A full room answers 503 `queue_full`.
6. **Worker.send.** It takes the body, rewrites `model` to the engine's own name, and sends it with
   httpx to `127.0.0.1:<port>`.
7. **The engine** is a separate process with its own venv: llama-server (C++), vLLM (Python, §D.2)
   or a stdlib worker (`ThreadingHTTPServer`). It outputs SSE bytes. It is a separate process
   because each engine has its own dependencies and lifecycle, and is unloaded when idle.
8. **StreamRelay** (`server/api/routes/openai/stream_relay.py`). It takes the upstream bytes and
   outputs them unchanged with `aiter_raw`. The replica counts as busy until the last chunk. A
   client that goes away cancels the upstream.

**Final output:** the engine's own OpenAI SSE stream, byte for byte (`data:` chunks, then
`data: [DONE]`), with the gateway's `X-Request-Id`.

### D.2 vLLM (Python frontend; the Rust frontend variant is noted at the end)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    api["API server<br/>Python FastAPI · asyncio · N processes on one reuse_port socket"]
    rend["Renderer<br/>Python + Rust tokenizers · thread pool"]
    lb["AsyncLLM + DP load balancer<br/>Python · asyncio"]
    core["EngineCore: scheduler + KV manager<br/>Python · own process, busy loop + IO threads"]
    mq[("shared-memory MessageQueue")]
    wk["GPU workers TP/PP<br/>Python + CUDA · one process per GPU"]
    out["OutputProcessor + detokenizer<br/>Python + Rust DecodeStream · asyncio task"]
    coord["DP coordinator<br/>Python · own process"]
    c -->|"HTTP POST · JSON chat request"| api
    api -->|"in-process · messages"| rend
    rend -->|"in-process · token ids + multimodal features"| lb
    lb -->|"ZMQ ROUTER to DEALER · EngineCoreRequest msgpack"| core
    core -->|"pickle · SchedulerOutput diffs"| mq
    mq -->|"shared memory · batch of sequences"| wk
    wk -->|"NCCL · tensor-parallel collectives"| wk
    wk -->|"shared memory · sampled token ids"| core
    core -->|"ZMQ PUSH to PULL · EngineCoreOutputs msgpack"| out
    out -->|"in-process · text deltas"| api
    api -->|"SSE stream of text deltas, then [DONE]"| c
    coord -.->|"ZMQ XPUB · queue stats per engine"| lb
    core -.->|"ZMQ PUB · KV events msgpack"| coord
```

1. **API server**: one of N uvicorn/FastAPI processes accepts the request from a shared
   `reuse_port` socket. N is set by `--api-server-count` because "the API server process can
   become a bottleneck" [V1][V19]. Pydantic validates the JSON.
2. **Renderer**: it takes the messages and outputs token ids and multimodal features. It applies
   the Jinja2 chat template and tokenizes in a thread pool; multimodal work runs in a separate
   single-worker executor [V10].
3. **AsyncLLM**: it builds an `EngineCoreRequest` (`msgspec.Struct(array_like=True)`). The DP load
   balancer picks an engine using stats from the coordinator. The request is sent as a multipart
   ZMQ message, with tensors as out-of-band frames [V3][V4][V5].
4. **EngineCore** is a separate process so CPU work ("tokenization, multimodal input processing,
   de-tokenization, and request streaming") overlaps the execution loop [V20]. Its IO threads
   decode the input; the scheduler and KV manager allocate blocks and match the prefix cache. It
   outputs a `SchedulerOutput` of diffs [V6].
5. **MultiprocExecutor**: it writes that output into the shared-memory ring buffer, pickled with
   out-of-band buffers. Every worker reads it [V8][V9].
6. **GPU workers** (one process per GPU) run the forward pass, with NCCL collectives across TP
   ranks. The output rank returns the sampled token ids through its response queue [V9].
7. **EngineCore** turns them into `EngineCoreOutputs` (token-id deltas plus stats) and PUSHes them
   to the originating frontend [V5].
8. **OutputProcessor** (an asyncio task in the API server): incremental detokenization with Rust
   `DecodeStream`, stop strings, logprobs, metrics [V11].
9. **The serving generator** runs the reasoning and tool parsers and writes SSE.

**Rust variant (opt-in, 2026).** Steps 1–3, 8 and 9 run in a single tokio process (axum,
minijinja, `tokenizers` crate). It speaks the same ZMQ + msgpack (rmp-serde) to the unchanged
Python EngineCore, so steps 4–7 do not change [V15].

**Final output:** an SSE stream of `chat.completion.chunk` objects, then `data: [DONE]`.

### D.3 vLLM production stack

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    r["vllm_router<br/>Python FastAPI · asyncio"]
    k["K8s pod watcher<br/>Python · thread"]
    lmc["LMCache controller<br/>Python"]
    pod["vLLM pod<br/>see D.2"]
    c -->|"HTTP POST · JSON chat request"| r
    r -->|"aiohttp HTTP · same JSON, streamed"| pod
    pod -->|"HTTP SSE · chunk lines"| r
    r -->|"SSE stream of text deltas, then [DONE]"| c
    k -.->|"K8s API watch · endpoint list"| r
    r -.->|"kvaware: where is this prefix?"| lmc
```

1. **vllm_router** (Python, asyncio). It takes the JSON request and outputs a chosen pod. It
   chooses with round-robin, session, prefix-aware or KV-aware routing [PS2].
2. **The pod watcher** keeps the endpoint list from the Kubernetes API in a background thread [PS1].
3. **KV-aware routing** asks the LMCache controller which pod holds the prefix [PS2].
4. **aiohttp** streams the request to the pod, which runs §D.2, and relays the SSE bytes back.

**Final output:** the pod's SSE stream, relayed unchanged.

### D.4 vllm-project/router (Rust; a fork of SGLang's model gateway)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    rt["vllm router<br/>Rust axum · tokio"]
    tk["chat template + tokenizer<br/>Rust vllm-chat, vllm-tokenizer · tokio"]
    fe["vLLM Rust frontend gRPC<br/>Rust tonic · tokio"]
    core["EngineCore + workers<br/>Python · processes, see D.2"]
    ev["vLLM KV event publishers"]
    c -->|"HTTP POST · JSON chat request"| rt
    rt -->|"in-process · messages"| tk
    tk -->|"gRPC · GenerateStream with token ids"| fe
    fe -->|"ZMQ msgpack · EngineCoreRequest"| core
    core -->|"ZMQ msgpack · token-id deltas"| fe
    fe -->|"gRPC stream · GenerateResponse tokens"| rt
    rt -->|"SSE stream of text deltas, then [DONE]"| c
    ev -.->|"ZMQ SUB · KV events msgpack"| rt
```

1. **The router** (axum/tokio) receives the request. Its KV-aware policy scores workers against an
   index fed by ZMQ KV events, with replay [VR3].
2. **For a `grpc://` worker**, it renders the template and tokenizes in Rust, then sends
   `GenerateStream{TokenIds}` over tonic [VR2]. For an `http://` worker it reverse-proxies the SSE
   instead.
3. **The Rust frontend's gRPC listener** forwards over ZMQ to the Python engine, as in §D.2 steps
   4–7 [V15].
4. **The router** detokenizes the streamed responses and builds the OpenAI SSE.

**Final output:** SSE text deltas, then `[DONE]`.

### D.5 vLLM semantic router (Go)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    sr["semantic router<br/>Go · goroutines"]
    mr["model runtime vllm-srun<br/>Python PyTorch · own process"]
    v["chosen vLLM backend<br/>see D.2"]
    c -->|"HTTP POST · JSON chat request"| sr
    sr -->|"HTTP · text to classify"| mr
    mr -->|"HTTP · intent, PII and jailbreak scores"| sr
    sr -->|"HTTP · request for the chosen model"| v
    v -->|"HTTP SSE · chunk lines"| sr
    sr -->|"SSE stream of text deltas, then [DONE]"| c
```

1. **The Go router** receives the request in standalone mode, the default. In `extproc` mode,
   Envoy receives it and streams headers and body to the router over ext-proc gRPC [SR2].
2. **Classification and decision models** run in the Python `vllm-srun` runtime, called over HTTP
   [SR3].
3. **The router** picks a model and backend. In ext-proc mode it returns header and route
   mutations to Envoy instead. It then forwards over HTTP to vLLM.
4. **The response** streams back through the router (or Envoy), where response transforms apply.

**Final output:** the backend's SSE stream, possibly transformed.

### D.6 SGLang behind its in-repo `sgl-router`

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    rt["sgl-router<br/>Rust axum · tokio"]
    http["HTTP server + TokenizerManager<br/>Python FastAPI · asyncio, main process"]
    sch["Scheduler + TpModelWorker<br/>Python + CUDA · one process per TP rank"]
    det["DetokenizerManager<br/>Python · own process"]
    ev["KV events"]
    c -->|"HTTP POST · JSON chat request"| rt
    rt -->|"HTTP h2c /generate · input_ids"| http
    http -->|"ZMQ ipc PUSH · TokenizedGenerateReqInput, pickle"| sch
    sch -->|"NCCL · TP all-reduce"| sch
    sch -->|"ZMQ · BatchTokenIDOutput"| det
    det -->|"ZMQ · BatchStrOutput text"| http
    http -->|"HTTP stream · text chunks"| rt
    rt -->|"SSE stream of text deltas, then [DONE]"| c
    ev -.->|"ZMQ SUB msgpack · radix tree updates"| rt
```

1. **sgl-router** (Rust) renders the chat template and tokenizes. It picks an engine by load, KV
   prefix match or session, using a radix tree fed by ZMQ + msgpack KV events. It forwards
   `input_ids` to `/generate` [S12].
2. **HTTP server + TokenizerManager** share the main process. "HTTP server, Engine, and
   TokenizerManager all run in the main process" [S14]. It skips tokenizing when ids are given and
   builds a `TokenizedGenerateReqInput`. Multimodal preprocessing also runs here [S2].
3. **TokenizerManager → Scheduler** over a ZMQ `ipc://` PUSH, pickle by default [S3][S13]. With TP,
   rank 0 broadcasts the request to the other ranks over gloo [S4].
4. **The Scheduler** does the radix/HiCache prefix match and batching, then runs the forward pass
   in-process, with NCCL across TP ranks. It outputs token ids [S4].
5. **DetokenizerManager** (its own process) detokenizes incrementally and returns `BatchStrOutput`
   [S5].
6. **TokenizerManager** wakes the request's asyncio event, and the handler streams.
7. **The router** builds the OpenAI SSE itself, including tool and reasoning parsing [S12].

**Alternatives:**
- With `SGLANG_RUST_SERVER=1`, steps 2, 3, 5 and 6 become Rust threads inside the scheduler
  process, through PyO3 [S11].
- With SMG, see §D.7.

**Final output:** SSE text deltas, then `[DONE]`.

### D.7 SMG (Shepherd Model Gateway), token-in/token-out over gRPC

```mermaid
flowchart LR
    c["Client<br/>OpenAI, Anthropic or Responses SDK"]
    g["SMG gateway<br/>Rust axum + tonic · tokio"]
    sv["smg-grpc-servicer<br/>Python grpc aio · in the engine"]
    sch["SGLang Scheduler<br/>Python + CUDA · processes"]
    mesh["SMG peers<br/>Rust · SWIM gossip"]
    c -->|"HTTP POST · JSON chat request"| g
    g -->|"gRPC Generate · TokenizedInput.input_ids"| sv
    sv -->|"ZMQ · tokenized request"| sch
    sch -->|"ZMQ · output token ids"| sv
    sv -->|"gRPC stream · token ids"| g
    g -->|"SSE stream of text deltas, then [DONE]"| c
    mesh -.->|"gRPC gossip · CRDT state"| g
```

1. **SMG** (Rust) authenticates the request (JWT, API keys, rate limits), renders the template,
   tokenizes, and picks a worker [SMG2].
2. **It sends `Generate(TokenizedInput)`** over gRPC [SMG1].
3. **The servicer** in the engine relays to the scheduler over ZMQ [SMG3]. Token ids stream back.
4. **SMG detokenizes** and runs the parsers, so no Python tokenizer or detokenizer runs at all.
   The reason, in its own words: "Pure Rust. No GIL." [SMG2]

**Final output:** SSE text deltas, then `[DONE]`.

### D.8 NVIDIA Dynamo

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    fe["Frontend: HTTP + preprocessor<br/>Rust axum · tokio, launched from Python"]
    rt["KV-aware router<br/>Rust · tokio"]
    wk["Worker ingress<br/>Rust tokio + PyO3"]
    h["Worker handler + engine<br/>Python uvloop · vLLM, SGLang or TRT-LLM in-process"]
    pf["Prefill worker<br/>Python + engine"]
    disc[("etcd leases or K8s CRs")]
    pln["Planner<br/>Python · asyncio"]
    c -->|"HTTP POST · JSON chat request"| fe
    fe -->|"in-process · PreprocessedRequest: token ids + sampling"| rt
    rt -->|"TCP request plane · TwoPartCodec + msgpack"| wk
    wk -->|"PyO3 call · request into async generator"| h
    h -.->|"disaggregated: prefill first"| pf
    pf -->|"NIXL over NVLink or RDMA · KV blocks"| h
    h -->|"TCP response plane · token-id chunks"| fe
    fe -->|"SSE stream of text deltas, then [DONE]"| c
    h -.->|"ZMQ event plane msgpack · KV events"| rt
    disc -.->|"discovery · live instances"| rt
    pln -.->|"metrics in, replica counts out"| disc
```

1. **The frontend** is a Rust axum server, started from Python (`python -m dynamo.frontend`) [D2].
   It renders the chat template (minijinja) and tokenizes (HF tokenizers crate) into a
   `PreprocessedRequest` [D9][D10].
2. **The router** (Rust, in-process or standalone) scores workers: prefill blocks minus prefix
   overlap, plus decode load. Its radix index is fed by KV events over the ZMQ event plane [D6][D18].
3. **The request plane** is TCP by default, with a TwoPartCodec frame and a msgpack body [D4][D5].
4. **The worker's Rust ingress** calls the Python handler through PyO3. The handler runs the engine
   (e.g. vLLM `AsyncLLM`) in-process and yields token ids [D7][D19].
5. **Disaggregated mode**: a prefill worker runs first and returns transfer parameters; the decode
   worker pulls KV blocks over NIXL [D11].
6. **Token chunks return** over the response plane. The frontend detokenizes, runs the tool and
   reasoning parsers, and writes SSE.
7. **In the background**, the Python Planner reads metrics and the Go operator reconciles replica
   counts [D15][D14].

Why the split: "Built in Rust for performance, Python for extensibility" [D1].

**Final output:** SSE text deltas, then `[DONE]`.

### D.9 llm-d (with prefill/decode disaggregation)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    px["Proxy<br/>Envoy C++ or agentgateway Rust · event loop"]
    epp["EPP: parse, flow control, score<br/>Go · goroutine per ext-proc stream"]
    rnd["Render endpoint<br/>vLLM Python"]
    sc["Routing sidecar in decode pod<br/>Go · goroutines"]
    pre["Prefill vLLM<br/>Python · processes"]
    dec["Decode vLLM<br/>Python · processes"]
    idx[("KV indexer in the EPP<br/>Go")]
    c -->|"HTTP POST · JSON chat request"| px
    px -->|"Envoy ext-proc gRPC · headers + body"| epp
    epp -->|"HTTP · messages to render"| rnd
    rnd -->|"HTTP · token ids"| epp
    epp -->|"ext-proc · x-gateway-destination-endpoint + prefiller header"| px
    px -->|"HTTP · chat request"| sc
    sc -->|"HTTP · max_tokens 1, do_remote_decode"| pre
    pre -->|"HTTP · kv_transfer_params"| sc
    sc -->|"HTTP · request + kv_transfer_params"| dec
    pre -->|"NIXL RDMA · KV blocks"| dec
    dec -->|"HTTP SSE · chunk lines"| sc
    sc -->|"HTTP SSE"| px
    px -->|"SSE stream of text deltas, then [DONE]"| c
    dec -.->|"ZMQ PUB msgpack · KV events"| idx
    idx -.->|"prefix scores"| epp
```

1. **The proxy** (Envoy, agentgateway, …) receives the request. It hands headers and body to the
   EPP over an ext-proc stream in full-duplex mode [LD3].
2. **The EPP** (Go) parses the body. To get token ids it calls the engine's render endpoint, or
   estimates [LD5]. Flow control holds the request in a priority → fairness → ordering queue until
   the saturation gate opens [LD4].
3. **The scheduler** runs filter → score → pick for the decode and prefill profiles. The KV indexer
   (Go, fed by ZMQ + msgpack events) supplies prefix scores [LD5].
4. **The EPP answers** with the decode endpoint and the prefill host in headers [LD6].
5. **The decode pod's routing sidecar** sends the prompt to prefill with `max_tokens=1` and gets
   `kv_transfer_params` back. It then sends the request to its local decode vLLM, which pulls KV
   blocks over NIXL [LD6][LD11].
6. **SSE flows back** through the sidecar and the proxy (and through the EPP's stream).

Why the EPP is separate: it gives "LLM-aware load balancing … without reimplementing a
full-featured network proxy" (llm-d router README).

**Final output:** SSE text deltas, then `[DONE]`.

### D.10 Gateway API Inference Extension (with any conformant Envoy-based gateway)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    gw["Gateway<br/>Envoy C++ · worker threads"]
    epp["Endpoint picker<br/>Go · goroutines"]
    ms["Model server pod<br/>vLLM or SGLang"]
    k8s[("InferencePool CRD + pods")]
    c -->|"HTTP POST · JSON chat request"| gw
    gw -->|"ext-proc gRPC · headers + body"| epp
    epp -->|"ext-proc · x-gateway-destination-endpoint ip:port"| gw
    gw -->|"HTTP · same request"| ms
    ms -->|"HTTP SSE"| gw
    gw -->|"SSE stream of text deltas, then [DONE]"| c
    ms -.->|"Prometheus scrape · waiting, running, KV use"| epp
    k8s -.->|"K8s watch · pool membership"| epp
```

1. **An HTTPRoute** sends the request to an InferencePool backend [GI4].
2. **The gateway** asks the pool's EPP over ext-proc. The EPP answers with an endpoint in a header
   and in metadata, or with an ImmediateResponse 503/429. If the EPP is down, `failureMode`
   (FailOpen/FailClose) decides [GI2].
3. **The gateway** sends the request to that pod. The pod must speak the OpenAI API and export the
   model-server-protocol gauges [GI3].
4. **The served endpoint** is reported back in `x-gateway-destination-endpoint-served` [GI2].

Why: ext-proc lets "any conformant industry-grade L7 proxy" be the gateway [GI2][GI6].

**Final output:** the model server's SSE stream.

### D.11 KServe (LLMInferenceService; the classic predictor at the end)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    ctl["KServe controller<br/>Go · reconcilers"]
    gw["Managed Gateway<br/>Envoy Gateway C++/Go"]
    epp["EPP<br/>Go, llm-d"]
    v["vLLM workloads<br/>Deployment or LWS, Python"]
    si["storage initializer<br/>Python init container"]
    c -->|"HTTP POST · JSON chat request"| gw
    gw -->|"ext-proc · endpoint pick"| epp
    gw -->|"HTTP · request to picked pod"| v
    v -->|"HTTP SSE"| gw
    gw -->|"SSE stream of text deltas, then [DONE]"| c
    ctl -.->|"creates Gateway, HTTPRoute, InferencePool, EPP, workloads"| gw
    si -.->|"hf, s3 or pvc weights to /mnt/models"| v
```

1. **The controller** (Go) turns an LLMInferenceService into a Gateway, HTTPRoute, InferencePool,
   EPP, and workloads (optionally prefill and decode) [K3][K4].
2. **The storage initializer** pulled the weights before start [K4].
3. **The request path** is that of llm-d (§D.9). KEDA scales the workloads.

**Classic predictor path:**
- ingress → (Knative activator, if scaled to zero) → queue-proxy (Go; counts concurrency for KPA);
- → the Python model server: FastAPI/uvicorn with `--workers` processes, or grpc.aio;
- it speaks the Open Inference Protocol v1/v2 (protobuf + OpenAPI) or OpenAI routes [K1][K2][K5].

**Final output:** SSE text deltas, then `[DONE]` (classic: a JSON or OIP response).

### D.12 Ray Serve LLM

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    px["Proxy actor or HAProxy<br/>Python uvicorn asyncio · or C"]
    ing["OpenAiIngress replica<br/>Python FastAPI · asyncio actor"]
    llm["LLMServer replica<br/>Python actor · vLLM engine inside"]
    gw["vLLM GPU workers<br/>Python · Ray actors in a placement group"]
    ctl["Serve Controller<br/>Python · asyncio actor"]
    gcs[("GCS<br/>C++")]
    c -->|"HTTP POST · JSON chat request"| px
    px -->|"DeploymentHandle · Ray actor call or HTTP"| ing
    ing -->|"Ray actor call, cloudpickle · or direct gRPC"| llm
    llm -->|"Ray actors + NCCL · batches"| gw
    gw -->|"sampled tokens"| llm
    llm -->|"streaming generator · text chunks"| ing
    ing -->|"SSE lines"| px
    px -->|"SSE stream of text deltas, then [DONE]"| c
    ctl -.->|"long-poll · ROUTE_TABLE, DEPLOYMENT_TARGETS"| px
    ctl -.->|"long-poll · replica set"| ing
    ctl -.->|"checkpoint state"| gcs
```

1. **The proxy** (one per node, Python), or HAProxy (C, from 2.55) [RY3][RY7], receives the request
   and forwards it to the ingress deployment.
2. **OpenAiIngress** parses the OpenAI JSON. Its DeploymentHandle router (power of two choices,
   prefix-aware or KV-aware) picks an LLMServer replica [RY4][RY6].
3. **The call** is a Ray actor call with cloudpickled arguments over Ray core gRPC, or direct gRPC
   in throughput mode [RY9][RY7].
4. **LLMServer** hands the request to the vLLM engine in the same process. vLLM's GPU workers are
   Ray actors in a placement group [RY5]. For P/D, KV moves over a NIXL connector [RY13].
5. **Chunks stream back** LLMServer → ingress → proxy: one deployment hop per token, unless direct
   streaming applies [RY12].
6. **The Controller** pushes the route table and replica sets by long-poll and autoscales from
   ongoing-request counts [RY2][RY14].

**Final output:** SSE text deltas, then `[DONE]`.

### D.13 Hugging Face TGI (archived)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    rt["Router: validation, tokenizer, v3 queue<br/>Rust axum · tokio"]
    s0["Model shard 0<br/>Python grpc aio + PyTorch"]
    s1["Model shard 1<br/>Python"]
    la["Launcher<br/>Rust · process supervisor"]
    c -->|"HTTP POST · JSON chat request"| rt
    rt -->|"gRPC over UDS · Prefill or Decode with Batch"| s0
    rt -->|"gRPC over UDS · same Batch"| s1
    s0 -->|"NCCL · tensor parallel"| s1
    s0 -->|"gRPC · Generation: token id + decoded text"| rt
    rt -->|"SSE stream of text deltas, then [DONE]"| c
    la -.->|"spawn one shard per GPU on a UDS"| s0
```

1. **The Rust router** validates the request, renders the template (minijinja) and tokenizes
   (`tokenizers` crate) [G3].
2. **The v3 queue** batches by token and block budget and checks its radix prefix cache [G6].
3. **It sends `Prefill`/`Decode`** with a `Batch` to every shard over gRPC on Unix sockets [G2].
4. **The Python shards** run the forward pass (NCCL across shards (?)) and return `Generation`
   (token id, logprob, decoded text) [G5].
5. **The router** loops `Decode`/`FilterBatch` and streams SSE. The Rust launcher supervises the
   shards [G4].

**Final output:** SSE text deltas, then `[DONE]`.

### D.14 Triton Inference Server (OpenAI frontend + TRT-LLM LLM-API model)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    fe["OpenAI frontend<br/>Python FastAPI · asyncio"]
    core["Triton core: scheduler, batcher<br/>C++ · threads"]
    stub["Python backend stub<br/>Python · own process per instance"]
    ex["TRT-LLM executor ranks<br/>Python + C++ · MPI processes"]
    c -->|"HTTP POST · JSON chat request"| fe
    fe -->|"pybind11 in-process · string tensors with the prompt"| core
    core -->|"shared memory · request tensors"| stub
    stub -->|"ZMQ · generate_async request"| ex
    ex -->|"NCCL · tensor parallel"| ex
    ex -->|"ZMQ · tokens and text"| stub
    stub -->|"shared memory · decoupled responses"| core
    core -->|"async iterator · responses"| fe
    fe -->|"SSE stream of text deltas, then [DONE]"| c
```

1. **The FastAPI OpenAI frontend** applies the chat template with an HF tokenizer [TR4].
2. **It calls the Triton core in-process** through the pybind11 `tritonserver` bindings [TR6]. The
   C++ scheduler or batcher hands the request to the model.
3. **The Python backend** runs each model instance as a separate stub process over shared memory
   "because of GIL" [TR3].
4. **The model's `model.py`** calls TRT-LLM's `generate_async`. That goes to the executor proxy,
   then over ZMQ to the MPI ranks [TL2][TL3].
5. **Decoupled responses** return over shared memory through the core to the frontend, which writes
   SSE.

**Final output:** SSE text deltas, then `[DONE]`.

### D.15 TensorRT-LLM `trtllm-serve`

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    srv["trtllm-serve<br/>Python FastAPI · asyncio"]
    px["GenerationExecutorProxy<br/>Python · in the server process"]
    w["Worker ranks: PyExecutor<br/>Python loop + C++ managers via nanobind · MPI or Ray processes"]
    pp["Postproc workers<br/>Python · processes"]
    c -->|"HTTP POST · JSON chat request"| srv
    srv -->|"in-process · token ids from HF tokenizer"| px
    px -->|"ZMQ · request, pickle + HMAC or protobuf"| w
    w -->|"NCCL or MPI · tensor parallel"| w
    w -->|"ZMQ · sampled token ids"| pp
    pp -->|"ZMQ · detokenized text"| srv
    srv -->|"SSE stream of text deltas, then [DONE]"| c
```

1. **FastAPI** applies the chat template and tokenizes with HF [TL1].
2. **The proxy** sends the request over a ZMQ queue to rank 0. The payload is pickle + HMAC by
   default, or protobuf `trtllm.engine.v1` [TL2][TL7].
3. **Each worker's `PyExecutor`** schedules in Python, calls the C++ KV and batch managers through
   nanobind, and runs the PyTorch forward pass [TL4].
4. **Token ids return** over ZMQ. Detokenization happens in the proxy or in postproc worker
   processes (which one is the default is (?)) [TL6].
5. **Disaggregated mode** instead POSTs to a context server, then a generation server; the KV moves
   over NIXL [TL5].

**Final output:** SSE text deltas, then `[DONE]`.

### D.16 Ollama (v0.40; GGUF through upstream llama-server)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    gin["gin handler + OpenAI middleware<br/>Go · goroutine per request"]
    sch["Scheduler<br/>Go · goroutines and channels"]
    run["Runner: llama-server<br/>C++ · thread pool + main loop, own process"]
    c -->|"HTTP POST · JSON chat request"| gin
    gin -->|"Go channel · LlmRequest"| sch
    sch -->|"Go channel · runner handle"| gin
    gin -->|"HTTP on 127.0.0.1 /completion · prompt + options, stream true"| run
    run -->|"HTTP SSE · content pieces"| gin
    gin -->|"SSE stream of chat.completion.chunk, then [DONE]"| c
    sch -.->|"exec llama-server, poll /health, evict idle"| run
```

1. **gin** routes `/v1/chat/completions` through the OpenAI middleware, which turns the request
   into `api.ChatRequest` and later rewrites NDJSON into SSE [O1][O7].
2. **The scheduler** (two goroutines) reuses a loaded runner, or evicts one (idle first) and starts
   a new one [O2].
3. **The runner** is upstream `llama-server`, started with `exec` on a free loopback port. Ollama
   uses it as is to "more rapidly pick up new capabilities from llama.cpp" [O3][O4]. On Windows a
   Job Object kills it with the parent.
4. **The prompt** is rendered in Go (renderer or template), with token counts from the runner's
   `/tokenize`, or passed to the runner's own template [O3].
5. **Ollama streams** from `/completion`. Go parsers split thinking and tool calls; the result goes
   out as NDJSON, then through the middleware as SSE.

**Final output:** SSE `chat.completion.chunk` lines, then `[DONE]`.

### D.17 LocalAI

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    api["echo handler<br/>Go · goroutines"]
    ml["ModelLoader + watchdog<br/>Go · goroutines"]
    be["Backend process<br/>C++ llama.cpp gRPC server · or Python grpc aio"]
    c -->|"HTTP POST · JSON chat request"| api
    api -->|"in-process · model config, prompt or messages"| ml
    ml -->|"gRPC on 127.0.0.1 · PredictStream PredictOptions"| be
    be -->|"gRPC stream · Reply with text piece + token counts"| api
    api -->|"SSE stream of chat.completion.chunk, then [DONE]"| c
    ml -.->|"install OCI backend, start process, LoadModel, busy or idle"| be
```

1. **The echo handler** resolves the model's YAML config and either renders the prompt in Go or
   passes the messages for the backend to template [LA8].
2. **The ModelLoader** installs the backend (an OCI image) if needed, starts it on a free loopback
   port, and calls `LoadModel` [LA2]. Backends are separate processes so that "you can write your
   own backend in any language" [LA4].
3. **`PredictStream`** (server streaming, `backend.proto`) carries the prompt and the sampling
   options [LA1].
4. **The C++ backend** reuses llama.cpp's own server task queue and slots for tokenizing, decoding
   and sampling [LA7]. A Python backend implements the same RPC with grpc.aio.
5. **Each `Reply`** (a text piece plus counts) becomes a chunk. The watchdog later evicts idle
   backends [LA3].

**Final output:** SSE `chat.completion.chunk` lines, then `[DONE]`.

### D.18 Xinference

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    api["REST API<br/>Python FastAPI · asyncio"]
    sup["SupervisorActor<br/>Python · Xoscar actor, own process"]
    ma["ModelActor + engine<br/>Python · sub-pool subprocess per model"]
    c -->|"HTTP POST · JSON chat request"| api
    api -->|"Xoscar RPC cloudpickle · get_model"| sup
    sup -->|"Xoscar RPC · ModelActor reference"| api
    api -->|"Xoscar RPC · chat messages"| ma
    ma -->|"Xoscar generator · chunks"| api
    api -->|"SSE stream of text deltas, then [DONE]"| c
```

1. **The REST API** receives the request [XI1].
2. **The supervisor** picks a replica round-robin and returns the actor reference [XI2].
3. **The API calls `chat`** on the ModelActor directly, over Xoscar RPC with cloudpickle [XO2].
4. **The ModelActor** runs in its own sub-pool subprocess, created per model to isolate engines and
   GPUs [XI3]. It runs vLLM, SGLang, llama.cpp or transformers, and streams chunks back through
   an `@xo.generator` [XI4].
5. **The API** wraps the chunks as SSE.

**Final output:** SSE text deltas, then `[DONE]`.

### D.19 LMCache (multi-process mode): one KV retrieve on a prefix hit inside a vLLM request

```mermaid
flowchart LR
    sch["vLLM scheduler-side connector<br/>Python · EngineCore process"]
    wk["vLLM worker-side connector<br/>Python · GPU worker process"]
    srv["LMCache server<br/>Python + CUDA kernels · own process per node"]
    l2[("L2 tiers<br/>Mooncake, Valkey, S3, NIXL peers")]
    co["LMCache coordinator<br/>Python FastAPI"]
    sch -->|"gRPC protobuf · LOOKUP with chunk hashes"| srv
    srv -->|"async prefetch · KV chunks L2 to L1"| l2
    sch -->|"gRPC · QUERY_PREFETCH_STATUS"| srv
    srv -->|"gRPC · hit token count"| sch
    wk -->|"gRPC · RETRIEVE block ids"| srv
    srv -->|"CUDA IPC copy · KV blocks into vLLM GPU memory"| wk
    co -.->|"membership, heartbeats"| srv
```

1. **At start-up**, the worker registers its GPU KV tensors by exporting CUDA IPC handles to the
   server [LM1].
2. **The scheduler-side connector** sends `LOOKUP` with token-chunk hashes over gRPC. The server
   starts a prefetch [LM1][LM2].
3. **The server** checks L1 (DRAM). On a miss it prefetches from L2 (Mooncake, Valkey, S3) or reads
   from a peer by RDMA [LM4].
4. **`QUERY_PREFETCH_STATUS`** returns the number of hit tokens, and vLLM allocates blocks.
5. **The worker sends `RETRIEVE`.** The server's CUDA kernels copy KV from L1 into vLLM's blocks
   through the IPC mapping [LM6].

Why a separate process: the server's "Python GIL and CPU work … do not compete with vLLM's
inference threads", and "a cache-related issue does not crash the inference engine" [LM1].

**Final output** (to the engine, not a client): the prefix's KV blocks in vLLM's GPU cache.
Prefill runs only for the uncached suffix.

### D.20 Mooncake: the decode side fetches prefill KV (SGLang P/D)

```mermaid
flowchart LR
    dec["Decode scheduler<br/>Python · SGLang process"]
    boot["Prefill bootstrap server<br/>Python aiohttp"]
    pre["Prefill scheduler + transfer thread<br/>Python · SGLang process"]
    te["Transfer Engine<br/>C++ · worker threads per NIC"]
    meta[("metadata: etcd, Redis or HTTP")]
    dec -->|"HTTP /route · where are the prefill ranks?"| boot
    dec -->|"ZMQ PUSH msgspec · KV page indices + buffer addresses"| pre
    pre -->|"nanobind call · batch_transfer_sync"| te
    te -->|"RDMA write, multi-NIC · KV blocks GPU to GPU"| dec
    pre -->|"ZMQ · transfer status"| dec
    meta -.->|"segment descriptors"| te
```

1. **The router** sends the request to both prefill and decode, with a bootstrap room [S12].
2. **The decode scheduler** reserves KV slots and asks the prefill bootstrap server where the
   ranks are [S8].
3. **Decode tells prefill**, over ZMQ, where its KV pages are [S8].
4. **After the forward pass**, the prefill side calls the C++ Transfer Engine through nanobind
   [MC7]. The engine resolves the remote segment from metadata; the payload never passes through
   metadata [MC2]. It then does one-sided RDMA writes, striped over NICs [MC1].
5. **A status message** tells decode to start.

The Store variant: the client asks the C++ master for replica locations over coro_rpc, then reads
the data directly by RDMA, bypassing the master [MC3][MC4].

**Final output** (to the decode engine): the request's KV blocks in its GPU memory, ready to
decode.

### D.21 LiteLLM proxy: one chat proxied to a provider

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK, virtual key"]
    px["Proxy worker<br/>Python FastAPI · asyncio, one of N processes"]
    rd[("Redis<br/>counters, cooldowns")]
    pg[("Postgres via Prisma<br/>Rust query engine")]
    rt["litellm.Router<br/>Python · in-process"]
    pv["Provider API<br/>remote"]
    c -->|"HTTP POST · JSON chat request"| px
    px -->|"in-process · authorised request"| rt
    rt -->|"HTTPS · provider-format request"| pv
    pv -->|"HTTPS SSE · provider chunks"| rt
    rt -->|"in-process · OpenAI-format chunks"| px
    px -->|"SSE stream of chat.completion.chunk, then [DONE]"| c
    px -.->|"key, budget, TPM and RPM checks"| rd
    px -.->|"key lookup on cache miss; batched spend writes"| pg
```

1. **A uvicorn worker** (one of `--num_workers` processes) receives the request [LL1].
2. **Key auth** goes through an in-memory cache, then Redis, then Postgres. Rate and budget hooks
   increment Redis counters that every worker shares [LL2][LL3].
3. **The router** picks a deployment (simple-shuffle by default), skipping those in cooldown [LL2].
4. **The provider adapter** translates OpenAI JSON into the provider's format and streams over
   HTTPS. `/v1/messages` may instead take the Rust fast path [LL4].
5. **Chunks are normalised** back to OpenAI format. Spend is written to Postgres in batches;
   metrics go to Prometheus's multiprocess directory [LL6].

**Final output:** SSE `chat.completion.chunk` lines, then `[DONE]`.

### D.22 BentoML: one service API call

```mermaid
flowchart LR
    c["Client<br/>HTTP or BentoML client"]
    arb["Circus arbiter<br/>Python · supervisor, owns the socket"]
    wk["Service worker<br/>Python uvicorn Starlette · asyncio, one of N processes"]
    bat["CorkDispatcher<br/>Python · asyncio, in the worker"]
    dep["Dependent Service<br/>Python · other processes or containers"]
    c -->|"HTTP POST · JSON or multipart input"| wk
    wk -->|"in-process · typed input"| bat
    bat -->|"in-process · adaptive batch"| wk
    wk -->|"HTTP over UDS or TCP · JSON or pickle"| dep
    dep -->|"HTTP · result"| wk
    wk -->|"JSON response, or an SSE stream when the API streams"| c
    arb -.->|"fork N workers sharing one socket fd"| wk
```

1. **Circus** owns the listening socket and runs `workers=N` processes, because "Python processes
   are subject to the GIL" [B1][B2].
2. **A worker** decodes the input into its typed form [B1].
3. **If the API is batchable**, the `CorkDispatcher` forms a batch within `max_latency_ms` [B4].
4. **A call to another Service** (`bentoml.depends`) goes over HTTP. In deployment that Service is
   another container, so CPU and GPU stages scale separately [B3].
5. **The result** returns as JSON. Streaming is supported (?).

**Final output:** a JSON response (or a stream, for streaming APIs).

### D.23 Text Embeddings Inference: one `/embed` call

```mermaid
flowchart LR
    c["Client<br/>HTTP or gRPC"]
    api["API<br/>Rust axum or tonic · tokio"]
    tok["Tokenizer workers<br/>Rust · std threads"]
    q["Batcher queue<br/>Rust · dedicated thread"]
    be["Backend<br/>Rust candle or ONNX Runtime · thread"]
    py["Python backend<br/>Python · own process"]
    c -->|"HTTP POST · JSON texts"| api
    api -->|"async channel · texts"| tok
    tok -->|"channel · token ids"| q
    q -->|"in-process · token-budget batch"| be
    q -.->|"or gRPC over UDS · embed.proto batch"| py
    be -->|"in-process · pooled vectors"| api
    api -->|"JSON array of embedding vectors"| c
```

1. **axum** (or tonic) takes the request; a semaphore bounds concurrency [E5].
2. **A tokenizer worker thread** produces token ids [E2].
3. **The queue thread** forms a batch by token budget [E3].
4. **The backend** runs in-process (candle or ort), or calls the Python backend over gRPC on a Unix
   socket [E4][E6].
5. **Pooling and normalisation** run, and the vectors return.

**Final output:** a JSON array of embedding vectors (or a gRPC `EmbedResponse`).

### D.24 llama.cpp `llama-server` (and router mode)

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    rtr["Router mode parent<br/>C++ · httplib threads"]
    http["HTTP worker thread<br/>C++ · httplib thread pool"]
    q["server_queue<br/>C++ · mutex + condition variable"]
    loop["Main loop: slots, batch, decode, sample<br/>C++ · one thread"]
    rpc["rpc-server<br/>C++ · remote host"]
    c -->|"HTTP POST · JSON chat request"| rtr
    rtr -->|"HTTP on 127.0.0.1 · same request to the model's child"| http
    http -->|"in-process · server_task with token ids"| q
    q -->|"in-process · task"| loop
    loop -.->|"optional ggml-rpc binary TCP · graph compute"| rpc
    loop -->|"queue_results · text piece"| http
    http -->|"SSE · data: chunk lines"| rtr
    rtr -->|"SSE stream of text deltas, then [DONE]"| c
```

1. **Router mode** (optional): the parent reads `model`, starts a child `llama-server` if needed
   (LRU unload), controls it over stdio, and proxies HTTP to it. "If one model crashes, others
   remain unaffected", and the router "never touches a GPU" [LC5][LC7][LC1].
2. **An HTTP pool thread** applies the Jinja template, tokenizes (libmtmd for images and audio),
   and posts tasks [LC2][LC3].
3. **The single main loop** assigns the task to a slot, reuses the prompt cache, and packs prefill
   and decode tokens from every slot into one batch. It decodes and samples [LC3][LC4].
4. **Each token** becomes a text piece on the result queue. The HTTP thread writes SSE.
5. **With an RPC backend**, graph compute goes to `rpc-server` over a custom binary TCP protocol
   [LC6].

**Final output:** SSE text deltas, then `[DONE]`.

### D.25 Envoy AI Gateway (now "Agent Router"): one chat to a provider

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    ev["Envoy<br/>C++ · worker threads"]
    xp["ExtProc sidecar<br/>Go · gRPC server over UDS"]
    rl["ratelimit service<br/>Go + Redis"]
    pv["Provider<br/>OpenAI, Bedrock, Anthropic"]
    ctl["Controller + Envoy Gateway<br/>Go"]
    c -->|"HTTP POST · JSON chat request"| ev
    ev -->|"ext-proc over UDS · headers + body"| xp
    xp -->|"ext-proc · model header, transformed body, credentials"| ev
    ev -->|"gRPC RLS · token budget check"| rl
    ev -->|"HTTPS · provider-format request"| pv
    pv -->|"HTTPS SSE · provider chunks"| ev
    ev -->|"ext-proc · chunks to transform back, usage"| xp
    ev -->|"SSE stream in OpenAI format"| c
    ctl -.->|"xDS · routes, clusters, ext-proc config"| ev
```

1. **Envoy** receives the request [EA3].
2. **The router-level ext-proc** (a Go sidecar over a Unix socket) extracts the model into a
   header. It is a sidecar because "Envoy does not support session affinity for External Processor
   access" [EA2].
3. **Rate limiting** checks the token budget over gRPC [EA4][EA5].
4. **The upstream-level ext-proc** transforms the body for the provider and injects credentials;
   it re-runs on retry or fallback [EA3].
5. **On the way back**, ext-proc translates the chunks into OpenAI format and extracts usage. The
   budget is charged after completion.

**Final output:** an SSE stream in OpenAI format.

### D.26 llama-swap

```mermaid
flowchart LR
    c["Client<br/>OpenAI SDK"]
    px["llama-swap proxy<br/>Go · goroutines"]
    up["Upstream server<br/>llama-server, vLLM or any OpenAI-compatible, own process"]
    c -->|"HTTP POST · JSON chat request"| px
    px -->|"HTTP reverse proxy · same bytes"| up
    up -->|"HTTP SSE"| px
    px -->|"SSE stream of text deltas, then [DONE]"| c
    px -.->|"swap group: stop others, start cmd, poll checkEndpoint, TTL unload"| up
```

1. **The proxy** reads the model id [LS1].
2. **It stops conflicting upstreams** and starts the model's `cmd:` as a child process: its own
   process group on Unix, process-tree cleanup on Windows. It polls `checkEndpoint` until ready.
3. **`httputil.ReverseProxy`** streams the request and the SSE through without parsing.
4. **After `ttl`** with no requests, the upstream stops.

**Final output:** the upstream's SSE stream, unchanged.

---
## Sources

Sources were read on 2026-12-01 to 12-09, on each project's default branch, unless a release is
named. Versions at that time:
- vLLM v0.35.0;
- SGLang main; SMG v1.15.0;
- Dynamo 1.7.1;
- TRT-LLM 1.3.0; Triton 2.75.0;
- TEI 1.10.1; TGI 3.3.7 (archived);
- llm-d 1.1.0; GIE 1.6.2; KServe 0.21.0;
- Ray 2.61.0; Xinference 5.0.0; BentoML 1.4.40; LiteLLM 1.113.0;
- Ollama 0.40.21; LocalAI 5.2.0; llama.cpp b13097; llama-swap v280;
- Mooncake 0.3.14; LMCache 0.5.9.

**vLLM** (`https://github.com/vllm-project/vllm/blob/main/` + path)
- [V1] vllm/entrypoints/cli/serve.py
- [V2] vllm/entrypoints/launchers/launcher.py
- [V3] vllm/v1/engine/__init__.py
- [V4] vllm/v1/serial_utils.py
- [V5] vllm/v1/engine/core_client.py
- [V6] vllm/v1/engine/core.py
- [V7] vllm/v1/engine/coordinator.py
- [V8] vllm/distributed/device_communicators/shm_broadcast.py
- [V9] vllm/v1/executor/multiproc_executor.py
- [V10] vllm/renderers/base.py
- [V11] vllm/v1/engine/detokenizer.py
- [V12] vllm/distributed/kv_events.py
- [V13] vllm/distributed/kv_transfer/kv_connector/factory.py
- [V14] vllm/v1/kv_offload/ARCHITECTURE.md
- [V15] rust/README.md (and rust/Cargo.toml, rust/proto/)
- [V16] rust/proto/inference.proto
- [V17] RFC #40846, the Rust frontend: https://github.com/vllm-project/vllm/issues/40846
- [V18] docs/design/metrics.md
- [V19] docs/serving/data_parallel_deployment.md
- [V20] https://vllm.ai/blog/2025-01-27-v1-alpha-release
- [V21] PR #12918 (pickle → msgpack): https://github.com/vllm-project/vllm/pull/12918
- [V22] PR #13790 (zero-copy tensors): https://github.com/vllm-project/vllm/pull/13790
- [V23] PR #18018 (pickle CVEs): https://github.com/vllm-project/vllm/pull/18018
- [V25] vllm/config/vllm.py
- [V26] vllm/entrypoints/serve/middleware/authenticate.py
- [V28] vllm/model_executor/model_loader/weight_utils.py

**vLLM satellites**
- [VR1] https://github.com/vllm-project/router/blob/main/README.md
- [VR2] https://github.com/vllm-project/router/blob/main/docs/backend/grpc.md
- [VR3] https://github.com/vllm-project/router/blob/main/docs/load_balancing/kv_aware.md
- [PS1] https://github.com/vllm-project/production-stack/blob/main/src/vllm_router/service_discovery.py
- [PS2] https://github.com/vllm-project/production-stack/blob/main/src/vllm_router/routers/routing_logic.py
- [PS3] https://github.com/vllm-project/production-stack/tree/main/operator/api/v1alpha1
- [PS4] https://github.com/vllm-project/production-stack/blob/main/helm/templates/scaledobject-vllm.yaml
- [SR1] https://github.com/vllm-project/semantic-router/blob/main/src/semantic-router/go.mod
- [SR2] https://github.com/vllm-project/semantic-router/blob/main/website/docs/installation/gateway-modes.md
- [SR3] https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/README.md

**SGLang and SMG** (`https://github.com/sgl-project/sglang/blob/main/` + path)
- [S1] python/sglang/srt/entrypoints/http_server.py
- [S2] python/sglang/srt/managers/tokenizer_manager.py
- [S3] python/sglang/srt/managers/io_struct.py
- [S4] python/sglang/srt/managers/scheduler.py
- [S5] python/sglang/srt/managers/detokenizer_manager.py
- [S6] python/sglang/srt/managers/data_parallel_controller.py
- [S7] python/sglang/srt/mem_cache/storage/
- [S8] python/sglang/srt/disaggregation/mooncake/conn.py (and disaggregation/common/conn.py)
- [S9] python/sglang/srt/disaggregation/kv_events.py
- [S10] rust/sglang-server/README.md
- [S11] python/sglang/srt/rust_server/server.py
- [S12] sgl-router/README.md
- [S13] python/sglang/srt/environ.py (`SGLANG_USE_PICKLE_IPC`)
- [S14] python/sglang/srt/entrypoints/engine.py
- [SMG1] https://github.com/lightseekorg/smg/blob/main/crates/grpc_client/proto/sglang_scheduler.proto
- [SMG2] https://pytorch.org/blog/lightseek-smg/
- [SMG3] https://github.com/lightseekorg/smg/blob/main/grpc_servicer/README.md
- [SMG4] https://github.com/lightseekorg/smg/blob/main/model_gateway/Cargo.toml
- [SMG5] https://github.com/lightseekorg/smg/blob/main/bindings/python/pyproject.toml

**NVIDIA Dynamo** (`https://github.com/ai-dynamo/dynamo/blob/main/` + path)
- [D1] README.md
- [D2] components/src/dynamo/frontend/main.py
- [D4] lib/runtime/src/distributed.rs
- [D5] lib/runtime/src/pipeline/network.rs
- [D6] https://github.com/ai-dynamo/dynamo/tree/main/lib/router
- [D7] lib/bindings/python/Cargo.toml
- [D8] lib/backends/common/README.md (and the sidecar-backends design page in docs/)
- [D9] https://crates.io/crates/dynamo-tokenizers
- [D10] https://crates.io/crates/dynamo-renderer
- [D11] https://github.com/ai-dynamo/nixl
- [D12] https://github.com/ai-dynamo/grove
- [D13] https://github.com/ai-dynamo/modelexpress
- [D14] https://github.com/ai-dynamo/dynamo/tree/main/deploy/operator
- [D15] https://github.com/ai-dynamo/dynamo/tree/main/components/src/dynamo/planner
- [D16] docs/fern/components/releases.data.ts (release notes: KVBM removed in v1.7.0)
- [D17] https://docs.nvidia.com/dynamo/v-0-9-0/design-docs/overall-architecture
- [D18] lib/runtime/src/transports/event_plane/codec.rs
- [D19] components/src/dynamo/vllm/worker_factory.py

**Triton, TensorRT-LLM, TGI, TEI**
- [TR1] https://github.com/triton-inference-server/common/blob/main/protobuf/grpc_service.proto
- [TR2] https://github.com/triton-inference-server/common/blob/main/protobuf/model_config.proto
- [TR3] https://github.com/triton-inference-server/python_backend (README)
- [TR4] https://github.com/triton-inference-server/server/tree/main/python/openai
- [TR5] https://github.com/triton-inference-server/server/blob/main/src/http_server.h
- [TR6] https://github.com/triton-inference-server/core/blob/main/python/tritonserver/_c/tritonserver_pybind.cc
- [TR7] https://github.com/triton-inference-server/server/blob/main/src/restricted_features.h
- [TL1] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/openai_server.py
- [TL2] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/executor/ipc.py
- [TL3] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/executor/executor.py
- [TL4] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/py_executor.py
- [TL5] https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/disagg-serving.md
- [TL6] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/executor/postproc_worker.py
- [TL7] https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/executor/zmq_wire/__init__.py
- [G1] https://github.com/huggingface/text-generation-inference/blob/main/README.md
- [G2] https://github.com/huggingface/text-generation-inference/blob/main/proto/v3/generate.proto
- [G3] https://github.com/huggingface/text-generation-inference/blob/main/router/Cargo.toml
- [G4] https://github.com/huggingface/text-generation-inference/blob/main/launcher/src/main.rs
- [G5] https://github.com/huggingface/text-generation-inference/blob/main/server/text_generation_server/server.py
- [G6] https://github.com/huggingface/text-generation-inference/tree/main/backends/v3/src
- [E1] https://github.com/huggingface/text-embeddings-inference/blob/main/proto/tei.proto
- [E2] https://github.com/huggingface/text-embeddings-inference/blob/main/core/src/tokenization.rs
- [E3] https://github.com/huggingface/text-embeddings-inference/blob/main/core/src/queue.rs
- [E4] https://github.com/huggingface/text-embeddings-inference/blob/main/backends/python/src/management.rs
- [E5] https://github.com/huggingface/text-embeddings-inference/blob/main/router/Cargo.toml
- [E6] https://github.com/huggingface/text-embeddings-inference/blob/main/backends/proto/embed.proto

**GIE, llm-d, KServe, Envoy AI Gateway**
- [GI1] https://github.com/kubernetes-sigs/gateway-api-inference-extension (README, releases)
- [GI2] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/docs/proposals/004-endpoint-picker-protocol/README.md
- [GI3] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/docs/proposals/003-model-server-protocol/README.md
- [GI4] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/api/v1/inferencepool_types.go
- [GI5] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/site-src/concepts/conformance.md
- [GI6] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/site-src/guides/implementers.md
- [GI7] https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/conformance/conformance.go
- [LD1] https://github.com/llm-d/llm-d-router (README, docs/architecture.md)
- [LD2] https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/epp.md
- [LD3] https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/proxy.md
- [LD4] https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/flow-control.md
- [LD5] https://github.com/llm-d/llm-d-kv-cache/blob/main/docs/architecture.md
- [LD6] https://github.com/llm-d/llm-d-router/blob/main/docs/disaggregation.md
- [LD7] https://github.com/llm-d/llm-d-autoscaling
- [LD9] https://github.com/llm-d/llm-d-kv-cache/blob/main/services/uds_tokenizer/README.md
- [LD10] https://github.com/llm-d/llm-d-router/blob/main/docs/operations.md
- [LD11] https://github.com/llm-d/llm-d/blob/main/docs/architecture/disaggregation/pd-disaggregation.md
- [K1] https://github.com/kserve/kserve/blob/HEAD/python/kserve/kserve/model_server.py
- [K2] https://github.com/kserve/kserve/tree/HEAD/docs/predict-api/v2
- [K3] https://kserve.github.io/website/docs/concepts/architecture/control-plane-llmisvc
- [K4] https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview
- [K5] https://kserve.github.io/website/docs/concepts/architecture/control-plane
- [K6] https://github.com/kserve/kserve/tree/HEAD/pkg/controller/v1alpha2/llmisvc
- [EA1] https://github.com/theagentrouter/agent-router (README)
- [EA2] https://github.com/theagentrouter/agent-router/blob/main/site/docs/concepts/architecture/control-plane.md
- [EA3] https://github.com/theagentrouter/agent-router/blob/main/site/docs/concepts/architecture/data-plane.md
- [EA4] https://github.com/theagentrouter/agent-router/blob/main/site/docs/capabilities/traffic/usage-based-ratelimiting.md
- [EA5] https://github.com/envoyproxy/ratelimit
- [EA6] https://www.envoyproxy.io/docs/envoy/latest/api-docs/xds_protocol

**Ray Serve, Xinference, BentoML, LiteLLM**
- [RY1] https://docs.ray.io/en/latest/serve/architecture.html
- [RY2] https://github.com/ray-project/ray/blob/master/python/ray/serve/_private/long_poll.py
- [RY3] https://github.com/ray-project/ray/blob/master/python/ray/serve/_private/proxy.py
- [RY4] https://github.com/ray-project/ray/blob/master/python/ray/serve/_private/router.py
- [RY5] https://docs.ray.io/en/latest/serve/llm/architecture/overview.html
- [RY6] https://docs.ray.io/en/latest/serve/llm/architecture/routing-policies.html
- [RY7] https://www.anyscale.com/blog/ray-serve-inference-lower-latency-higher-throughput-haproxy
- [RY9] https://docs.ray.io/en/latest/ray-core/objects/serialization.html
- [RY10] https://docs.ray.io/en/latest/ray-contribute/whitepaper.html
- [RY11] https://github.com/ray-project/ray/tree/master/src/ray/protobuf
- [RY12] https://docs.ray.io/en/latest/serve/llm/user-guides/direct-streaming.html
- [RY13] https://docs.ray.io/en/latest/serve/llm/architecture/serving-patterns/prefill-decode.html
- [RY14] https://github.com/ray-project/ray/blob/master/python/ray/serve/_private/autoscaling_state.py
- [XI1] https://github.com/xorbitsai/inference/blob/main/xinference/api/restful_api.py
- [XI2] https://github.com/xorbitsai/inference/blob/main/xinference/core/supervisor.py
- [XI3] https://github.com/xorbitsai/inference/blob/main/xinference/core/worker.py
- [XI4] https://github.com/xorbitsai/inference/blob/main/xinference/core/model.py
- [XO1] https://github.com/xorbitsai/xoscar/blob/main/python/xoscar/backends/indigen/pool.py
- [XO2] https://github.com/xorbitsai/xoscar/blob/main/python/xoscar/serialization/core.pyx
- [B1] https://github.com/bentoml/BentoML/blob/main/src/_bentoml_impl/server/serving.py
- [B2] https://github.com/bentoml/BentoML/blob/main/docs/source/build-with-bentoml/parallelize-requests.rst
- [B3] https://github.com/bentoml/BentoML/blob/main/docs/source/build-with-bentoml/distributed-services.rst
- [B4] https://github.com/bentoml/BentoML/blob/main/src/bentoml/_internal/marshal/dispatcher.py
- [B5] https://github.com/bentoml/Yatai
- [LL1] https://github.com/BerriAI/litellm/blob/main/litellm/proxy/proxy_cli.py
- [LL2] https://docs.litellm.ai/docs/routing
- [LL3] https://docs.litellm.ai/docs/proxy/prod
- [LL4] https://docs.litellm.ai/rust-migration
- [LL5] https://docs.litellm.ai/blog/rust-ai-gateway-benchmarks
- [LL6] https://docs.litellm.ai/docs/proxy/prometheus
- [LL7] https://github.com/RobertCraigie/prisma-client-py

**Ollama, LocalAI, llama.cpp, llama-swap**
- [O1] https://github.com/ollama/ollama/blob/main/server/routes.go
- [O2] https://github.com/ollama/ollama/blob/main/server/sched.go
- [O3] https://github.com/ollama/ollama/blob/main/llm/llama_server.go
- [O4] https://github.com/ollama/ollama/pull/16031
- [O5] https://github.com/ollama/ollama/blob/main/mlxrunner/client.go
- [O6] https://github.com/ollama/ollama/blob/main/discover/native_probe.go
- [O7] https://github.com/ollama/ollama/blob/main/middleware/openai.go
- [O8] https://github.com/ollama/ollama/blob/main/envconfig/config.go
- [O9] https://github.com/ollama/ollama/blob/main/server/download.go
- [LA1] https://github.com/mudler/LocalAI/blob/master/backend/backend.proto
- [LA2] https://github.com/mudler/LocalAI/blob/master/pkg/model/initializers.go
- [LA3] https://github.com/mudler/LocalAI/blob/master/pkg/model/watchdog.go
- [LA4] https://github.com/mudler/LocalAI/blob/master/docs/content/start/overview.md
- [LA5] https://github.com/mudler/LocalAI/blob/master/docs/content/administration/distributed-mode.md
- [LA6] https://github.com/mudler/LocalAI/blob/master/docs/content/administration/p2p.md
- [LA7] https://github.com/mudler/LocalAI/blob/master/backend/cpp/llama-cpp/grpc-server.cpp
- [LA8] https://github.com/mudler/LocalAI/blob/master/core/backend/llm.go
- [LC1] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- [LC2] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-http.cpp
- [LC3] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp
- [LC4] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-queue.h
- [LC5] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-models.cpp
- [LC6] https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-rpc/ggml-rpc.cpp
- [LC7] https://huggingface.co/blog/ggml-org/model-management-in-llamacpp
- [LC8] https://github.com/abetlen/llama-cpp-python
- [LS1] https://github.com/mostlygeek/llama-swap

**LMCache, Mooncake**
- [LM1] https://github.com/LMCache/LMCache/blob/dev/docs/source/mp/index.rst
- [LM2] https://github.com/LMCache/LMCache/blob/dev/docs/source/mp/request_transport.rst
- [LM3] https://github.com/LMCache/LMCache/blob/dev/docs/source/mp/coordinator.rst
- [LM4] https://github.com/LMCache/LMCache/blob/dev/docs/source/mp/p2p.rst
- [LM5] https://github.com/LMCache/LMCache/blob/dev/lmcache/integration/vllm/lmcache_mp_connector.py
- [LM6] https://github.com/LMCache/LMCache/blob/dev/docs/source/mp/deployment.rst
- [LM7] https://github.com/LMCache/LMCache/blob/dev/operator/README.md
- [MC1] https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md
- [MC2] https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/architecture.md
- [MC3] https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/store/mooncake-store.md
- [MC4] https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-store/src/rpc_service.cpp
- [MC5] https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-transfer-engine/src/transfer_metadata_plugin.cpp
- [MC6] https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/conductor/conductor-architecture-design.md
- [MC7] https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-integration/CMakeLists.txt
- [MC8] https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-store-rs/README.md

**Contract tooling and Python runtime**
- [P1] proto3 JSON mapping: https://protobuf.dev/programming-guides/json/
- [P2] Connect protocol: https://connectrpc.com/docs/protocol/
- [P3] buf breaking (FILE, PACKAGE, WIRE_JSON, WIRE): https://buf.build/docs/breaking/
- [P4] Go protojson options: https://pkg.go.dev/google.golang.org/protobuf/encoding/protojson
- [P5] Rust pbjson-build options: https://docs.rs/pbjson-build/latest/pbjson_build/struct.Builder.html
- [P6] typify (JSON Schema → Rust): https://github.com/oxidecomputer/typify
- [P7] go-jsonschema: https://github.com/omissis/go-jsonschema
- [P8] oasdiff: https://github.com/tufin/oasdiff
- [P10] PEP 779 (free-threaded Python supported in 3.14): https://peps.python.org/pep-0779/
- [P11] uvicorn multi-process supervisor (parent binds, passes sockets; Windows handled): https://github.com/encode/uvicorn/blob/master/uvicorn/supervisors/multiprocess.py
- [P12] `socket.share` / `fromshare` (Windows socket duplication): https://docs.python.org/3/library/socket.html#socket.socket.share

**omnia-infer** (this repository): `docs/architecture.md` §3, §5–§9; the 0.12 and 0.13 implementation plans; `src/omnia_infer/client/codec.py`, `inference/agents/messages.py`,
`inference/engines/launch.py`, `inference/engines/gauges.py`, `devices/probe.py`,
`server/api/routes/openai/stream_relay.py`, `workers/server.py`, `client/schemas/admin/machine.py`,
`tests/architecture/test_openapi_snapshot.py`.
