# Watching and measuring it

What the server is doing right now, what happened to one request, and how fast a model answers.

## What it is doing: `/metrics`

`GET /metrics` answers in the Prometheus text format, to any valid token (a use token is
enough; it never needs an admin one). It counts:

- **requests** by route, method, status, model and mode, and how long each took to answer
  (`omnia_infer_requests_total`, `omnia_infer_request_seconds`);
- for a streamed answer, the time to its first chunk and to its end, and whether the client
  stayed to the end (`omnia_infer_first_chunk_seconds`, `omnia_infer_stream_seconds`, `completed`
  or `disconnected`);
- the **waits** before a request is sent to its model: for a model to finish loading (`load`), for
  a free slot (`slot`), or while a model finishes its requests to make room for another
  (`door`) (`omnia_infer_queue_wait_seconds`);
- **model loads**, by how they ended (`ok`, `out_of_memory`, `failed`, `cancelled`), and how long
  a successful one took (`omnia_infer_loads_total`, `omnia_infer_load_seconds`);
- **where models were placed**: on a GPU already in use, a new one, after unloading an idle model,
  partly in system memory, or after waiting for a busy one (`omnia_infer_placements_total`);
- **"not now" answers** by code: `queue_full`, `model_not_ready`, `gpu_unavailable`,
  `engine_busy` (`omnia_infer_refusals_total`);
- **speed measurements** after a prepare or a first download, by engine, mode and outcome:
  `measured`, `skipped` (the GPU was busy, or nothing was downloaded), `failed` or `timeout`
  (`omnia_infer_calibrations_total`);
- right now: requests being answered and waiting, and models running or starting, per model
  (`omnia_infer_requests_in_flight`, `omnia_infer_requests_waiting`, `omnia_infer_replicas`);
- for a model with more than one copy, how its requests were spread: each choice by the reason
  that decided it (`omnia_infer_router_picks_total`), the prompt parts omnia-infer expected the
  chosen copy to hold already, or not (`omnia_infer_router_prefix_chunks_total`, `matched` or
  `missed`: the share expected is matched / (matched + missed); the engine's own counters say
  what really was), and the times every copy was saturated (`omnia_infer_router_saturated_total`,
  `shadow` or `refused`);
- for a vLLM model with more than one copy and `[engines.vllm] kv_events = true`, what the
  copies say their caches hold: the changes
  they reported (`omnia_infer_kv_events_total`) and how much omnia-infer knows of now
  (`omnia_infer_kv_index_blocks`); the prompt blocks the chosen copy held, or not
  (`omnia_infer_router_prefix_blocks_total`); the times a prompt was measured before choosing,
  and how long that took (`omnia_infer_router_tokenize_total` and
  `omnia_infer_router_tokenize_seconds`): by a copy (`ok`, or why not), or, with the tokenizer
  extra, by omnia-infer itself (`local_ok`; `local_partial`: only the start it had seen before
  was measured at once, the rest just after; `local_unsupported`: a request it leaves to the
  copy; `local_busy`, `local_timeout`, `local_error`: it was too busy or restarting, and the
  request was spread without its tokens; `local_mismatch`: its measurement differed from a
  copy's, and the copies measure that model from then on); how much of each prompt it had seen
  before (`omnia_infer_tokenizer_tokens_total`, `cached` and `encoded`: the share it could skip
  is cached / (cached + encoded)); and, for each answer that says it, the prompt tokens
  omnia-infer expected cached beside those the copy really had cached
  (`omnia_infer_router_cached_tokens_total`, `predicted` and `reported`, with
  `omnia_infer_router_prompt_tokens_total`: the cache hit rate is reported / prompt). These
  appear only once such a copy runs;
- with one process per GPU (`serve --agents per-gpu`, see [One process per GPU](managed-server.md#one-process-per-gpu)):
  those processes, `live` or `lost` (`omnia_infer_agents`), and each time one was lost, by the
  GPU's process and why (`omnia_infer_agent_losses_total`): `lease` (it stopped answering),
  `exited` (it ended), `replaced` (it came back and started over) or `fenced` (it stayed silent
  and was stopped); and the route table those processes may read: the times it was read
  (`omnia_infer_route_table_watches_total`, `changed` when the reader got a newer table,
  `unchanged` when it waited and nothing changed), the reads waiting now
  (`omnia_infer_route_table_watchers`) and the table's version
  (`omnia_infer_route_table_version`). These appear only in that mode;
- with other machines joined (`[nodes]`, see [A second GPU machine](managed-server.md#a-second-gpu-machine)):
  each machine, `1` live or `0` lost (`omnia_infer_node_up`), the seconds since it last reported
  (`omnia_infer_node_report_age_seconds`), the replicas it runs
  (`omnia_infer_node_replicas`) and `1` while it drains before stopping
  (`omnia_infer_node_draining`, see [upgrading](upgrading.md)); `omnia_infer_agent_losses_total` also counts each machine lost,
  by its name, with the reasons `unreachable` (its address could not be reached) and `revoked`
  (its token was revoked). These appear only with `[nodes]`;
- with tenants (`[tenants]`, see [sharing one server fairly](sharing.md)): each tenant's
  requests by what happened to them (`omnia_infer_tenant_requests_total`: `admitted`,
  `rate_limited`, `model` for a model it may not use, `displaced` when its place went to another
  tenant), its tokens, prompt or answer, as the model reported them or `estimated`
  (`omnia_infer_tenant_tokens_total`), how long its requests took and their first chunk
  (`omnia_infer_tenant_request_seconds`, `omnia_infer_tenant_first_chunk_seconds`) and its
  requests running now (`omnia_infer_tenant_requests_in_flight`); with one process per GPU,
  also the allowances handed out (`omnia_infer_quota_leases_total`) and the requests at once
  they hold (`omnia_infer_quota_slots_held`). These appear only with `[tenants]`;
- with gateway workers (`[gateway] workers` above 1, see [Use more CPU cores](managed-server.md#use-more-cpu-cores)):
  the workers by state, `ready`, `starting` or `draining` (`omnia_infer_gateway_workers`); each
  time one was started again, `exited` (it ended), `fenced` (it stopped answering and was
  stopped), `recycled` (replaced one at a time on request) or `rebound` (on Windows: every worker
  started again on a newly opened port after one ended) (`omnia_infer_gateway_worker_restarts_total`); the requests each worker took
  (`omnia_infer_gateway_worker_requests_total`, by worker: `gw-0`, `gw-1`, …); the CPU seconds
  each process used, the main one as `supervisor` (`omnia_infer_gateway_cpu_seconds`); how long
  a worker waited for the main process to admit a request, not counting the wait for a free
  slot (`omnia_infer_gateway_admit_seconds`); and the times a worker did not answer in time for
  one read of `/metrics` (`omnia_infer_gateway_scrape_misses_total`: that read shows its
  previous counts); how many workers run of each kind, `python` or the native `go`, and their
  version (`omnia_infer_gateway_worker_info`, since 1.1); and the requests a native worker sent
  without the prompt summary the router uses to keep a conversation on one copy of a model
  (`omnia_infer_gateway_unread_prompts_total`: 0 with the Python workers, and normally 0 with the
  native ones too). These appear only with workers. Every other count above is the sum of all
  the workers, so a dashboard reads the same whatever their number; and no count goes down when
  a worker crashes or is replaced (since 1.0), so `rate()` and `increase()` stay right;
- the server's version (`omnia_infer_build_info`), and whether it keeps its record of the
  copies' cached prompts in native code or in Python (`omnia_infer_kv_implementation_info`,
  `rust` or `python`; since 1.1).

**Are the workers evenly used?** Read `omnia_infer_gateway_worker_requests_total` twice, a few
minutes apart, and take each worker's increase: the largest over the average should stay
under about 1.25. Higher means a few clients each keep one connection and send most of the
requests (each connection stays on the worker that accepted it); more clients, or clients that
open a few connections each, even it out. A worker whose count does not grow at all is stuck or
starting again: `omnia_infer_gateway_worker_restarts_total` says which.

No metric carries an address, a prompt or a request's text, nor a token's name, except with
`[tenants]`, where each tenant is named, and a tenant is by default named after its token.

To have Prometheus read it, issue it a token of its own (`.venv/bin/omnia-infer token issue
prometheus`) and add a job like this one to its configuration:

```yaml
scrape_configs:
  - job_name: omnia-infer
    authorization:
      credentials: <token>
    static_configs:
      - targets: ["home-server:8721"]
```

Through a tunnel, use its address instead: `scheme: https` and `targets: ["<your-domain>"]`.

## What happened to one request

Every answer carries an `X-Request-Id` header. Send your own (letters, digits and `. _ : -`, up
to 128 characters) and the server keeps it; otherwise it makes one up. The same id reaches the
model's engine (vLLM uses it as its own request id) and ends every line the server logs while it
answers that request:

```
INFO     POST /v1/chat/completions 200 0.043s qwen2.5-14b-instruct/gpu first chunk 0.064s stream 3.912s completed from 127.0.0.1 [id 4f0c...]
```

That access line says the route, the status, the model and mode, the time to answer, for a
streamed answer the time to its first chunk and to its end, with tenants (`[tenants]`) the
tenant it was for (`for <tenant>`), and where the request came from. With
the service from the NVIDIA guide, the lines are in its journal:
`journalctl --user -u omnia-infer | grep <request id>`. An answered request to `/health` or
`/metrics` gets no access line, nor one whose caller left before it was answered: Omnia asks for
`/health` often, and the lines would bury the rest. A refused one still gets a line, so a scrape
turned away for its token shows here.

A client that went away before the end shows as `disconnected`; one that went away before any
answer at all shows status 500, because nothing was answered.

If the server itself fails on a request, the caller gets status 500 with the code
`internal_error` and the request id in its message and its `X-Request-Id` header. The full error
is in the same journal under that id.

## Logs as JSON lines

For a log collector, have every line written as one JSON object: in `config.toml`,

```toml
[logging]
format = "json"
```

or set `OMNIA_INFER_LOG_FORMAT=json` for the service (it takes precedence), then restart the
server. Each line holds `ts`, `level`, `logger`, `message` and, inside a request, `request_id`;
the access line adds `method`, `route`, `status`, `model`, `mode`, `seconds`,
`first_chunk_seconds`, `outcome` and `client`. Anything but `text` or `json` stops the server at
start with a `config` error.

## Where requests can go: `/admin/routes`

With an admin token, `GET /admin/routes` shows the route table: for each model and mode, its
copies in the order the server tries them (a tie goes to the first), each `READY` or
`STARTING`, with its machine, its device and the load its engine last reported (`requests_running`,
`requests_waiting`, `kv_usage_fraction`; a figure the engine does not give is left out, never
shown as 0), then the model's routing settings (`profile`, absent for a model with one copy) and
its limits (`sequence_limit`, `queue_depth` and the waits). `draining` is `true` while the model
holds new requests at its door to give its GPU to another one. A copy that stops leaves the table
at once; a copy on another machine leaves it when that machine is lost.

```
curl -s -H "Authorization: Bearer <admin token>" http://home-server:8721/admin/routes
```

`epoch` changes each time the server starts, and `version` grows each time the table changes.

## How fast a model answers: `bench`

`omnia-infer bench` sends streamed chat requests to any OpenAI-compatible server, this one or
another, and measures them. It needs no home folder and starts no server. Give it the key in the
environment, never on the command line:

```
export OMNIA_INFER_API_KEY=<token>
.venv/bin/omnia-infer bench --model qwen2.5-14b-instruct --mode gpu --concurrency 4 \
    --requests 64 --max-tokens 256 --ignore-eos --slo-ttft-ms 2000 --slo-tpot-ms 100
```

- `--url` is the server's address (`http://127.0.0.1:8721` by default), without `/v1`.
- `--concurrency` requests are in flight at once; each starts as soon as one ends.
- `--requests N` measures N requests (32 by default), or `--duration SECONDS` measures for that
  long.
- `--warmup` requests (1 by default) are sent first and not measured: the first one loads the
  model.
- `--max-tokens` and `--ignore-eos` make every answer the same length, so runs compare.
- `--slo-ttft-ms` and `--slo-tpot-ms` set what counts as a good answer, for the goodput.
- `--per-request` writes a line for each request; `--quiet` leaves only the JSON lines.
- `--shared-prefix CHARS` starts each request with a long system prompt of that many
  characters, and `--prefix-groups N` uses N different ones, in an order that is the same every
  run: how a model with several copies does when many requests start the same way.
- `--conversations N` sends chats of several turns instead: each request is the next turn of
  one of N conversations, with its earlier turns and answers, growing for `--turns` turns (8)
  of `--turn-chars` characters (600) each, then starting again. With `--shared-prefix` each
  conversation starts with its group's system prompt. When the model's answers say how much of
  each prompt was cached (vLLM with `kv_events` on), the table adds a `cache hit` line and
  the summary a `cache_hit_rate`.
- `--baseline-url URL` runs the same requests first against `URL`, the engine itself (a copy's
  own address, as `/admin/routes` shows it), then against `--url`. A last `overhead` line says
  what the server adds to the time to the first token (p50, p99) and to the whole answer (p99),
  and whether that is over 10 ms or 5 % of the p99 time to the first token.

It prints a table on the terminal and JSON lines on its output (`bench_start`, `request`,
`summary`), so a run can be kept and compared:

```
requests   64 completed, 0 failed in 62.52 s
                  p50       p90       p99      mean
TTFT ms          58.4      62.3      77.2      56.0
TPOT ms          15.1      15.1      15.1      15.1
ITL ms           15.1      15.4      15.8      15.1
E2E ms         3908.8    3911.9    3929.2    3905.7
throughput 262.1 tok/s, 1.02 req/s
goodput    1.02 req/s (64/64 met TTFT <= 2000 ms, TPOT <= 100 ms)
```

- **TTFT**: from sending a request to its first token of text.
- **TPOT**: the time per token after the first, for each answer.
- **ITL**: the time between two tokens, over every answer.
- **E2E**: from sending a request to the end of its answer.
- **throughput**: tokens, and answers, per second of the whole run.
- **goodput**: answers per second that met every limit you set; shown only when you set one.
- **errors**: the requests that failed, by code (`queue_full`, `model_not_ready`, ...).

Each request carries the id `bench-<run>-<n>`, so you can find it in the server's log. The
server's own "first chunk" can be shorter than bench's TTFT: the engine's first chunk often
holds no text yet.

It stops with exit code 1 (`bench_failed`) when no request succeeded, and with 130 when you press
Ctrl+C, after printing what it measured so far.
