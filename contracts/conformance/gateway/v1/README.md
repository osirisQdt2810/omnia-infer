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
