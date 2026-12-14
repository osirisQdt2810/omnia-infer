# Conformance vectors: omnia.gateway.v1

What any gateway worker or supervisor speaking the gateway channel must do with these bytes
(`../../../omnia/gateway/v1/gateway.proto`, `PROCESS.md` beside it, docs/architecture.md D27-D30).
Each file is plain JSON (or JSON lines), so an implementation in any language can replay them.

| Folder | Holds | An implementation must |
|---|---|---|
| `messages/` | one canonical encoding per message (golden files) | decode it to the same values, and write those values back byte-equal after sorting keys |
| `tolerant/` | `input` a reader must accept, and the canonical form it reads as (`expected`) | read `input` and write `expected` |
| `invalid/` | `input` a reader must refuse, and why (`reason`) | refuse it |
| `envelope/` | a byte stream (`hex`), the frame payloads in it (`payloads`), and whether the stream is broken (`error`) | read exactly those payloads from it, however it arrives in pieces, then find it broken or cleanly ended |
| `scenarios/` | a supervisor's pools, then frames a worker sends and the frames it is answered | as a supervisor, answer every frame exactly |
| `http/` | a session's setup (config, pools, tokens), then HTTP requests and what a client is answered (status, `Content-Type`, `Retry-After`, `X-Request-Id`, `WWW-Authenticate`, body) | as a worker, answer every request exactly as recorded (1.1) |

**Framing.** A frame is a flag byte (`0x00`; any other value is reserved and breaks the stream),
a big-endian uint32 length of at most 4 MiB, then that many bytes: the proto3 JSON of one
`Frame`. A stream that ends between frames ends cleanly; one that ends inside a frame is broken.

**Scenarios.** The first line holds `pools` (each `model`, `mode`, `replicas` (their keys, in
order), `sequence_limit`, `depth`, `fair` and `profile` (absent: none)) and a `comment`. Each
next line is a step: `send` (a frame, as a worker writes it, the worker named by `worker`), and
`expect` (the frames the supervisor answers that worker with, in order; `[]` for a one-way
message), or `lose` (the worker's stream ends) with `expect_counts` (each replica's requests in
flight and waiting, after it). Tickets are numbered from 1 per supervisor; call ids are the
worker's own.

**0.19 (D31).** `Admit.prompt` (`PromptInput`: the request's `path` and its UTF-8 `body`) asks
the supervisor to key the request itself, in its own tokenizer, before it admits it; blocks a
worker sends in `digest.blocks` are used as given and the prompt is then not read. A pool's
`kv_block_tokens` in a scenario's header says its replicas stream KV events at that block size,
the supervisor keying prompts with the synthetic byte-level tokenizer of
`tests/fakes/tokenizer_files.py` (`admit_with_prompt.jsonl`: `predicted_tokens` shows it keyed).

**HTTP transcripts (1.1, D44).** `http/<session>.jsonl` pins what a client sees from any worker:
recorded through the Python worker (`scripts/contracts/record_gateway_http.py`), replayed against another
by `tests/contracts/test_gateway_http_swap.py`. The first line is the setup (the home's
`config.toml`, the pools by model with how each replica answers, the tokens by name); each next
line is a request (its token by name, `"wrong"` for a wrong one; a JSON `body`, a `body_text` or
a `body_base64`; `"connection": "kept"` for the session's one kept connection) and its `expect`.
`<generated>` is an id the worker made (32 hex digits), `<version>` the version, `<source>` a
file FastAPI names; `"compare": "code"` pins only an error body's code.
