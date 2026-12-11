# Conformance vectors: omnia.kv.v1

What any agent relaying KV events, and any reader applying them, must do with these bytes
(`../../../omnia/kv/v1/kv.proto`, docs/architecture.md D16, D25 and D26). Each file is plain JSON
(or JSON lines), so a peer in any language can replay them.

| Folder | Holds | A reader must |
|---|---|---|
| `messages/` | one canonical encoding per message (golden files) | decode it to the same values, and write those values back byte-equal after sorting keys |
| `tolerant/` | `input` a reader must accept, and the canonical form it reads as (`expected`) | read `input` and write `expected` |
| `invalid/` | `input` a reader must refuse, and why (`reason`) | refuse it |
| `keys/` | a model, a block size, a prompt's `tokens`, and its block `keys` | reproduce `keys` exactly |
| `render/` | a request (`path`, `body` or `body_text`) and what the router asks the engine's `/tokenize` (`tokenize`, or null for nothing) | reproduce `tokenize` exactly |
| `tokenizer/` | recorded live from vLLM 0.16.0: a `/tokenize` body, the `tokens` it answered, and their `keys` | key `tokens` as `keys` |
| `streams/` | batches (`apply`: a `ReplicaKvEvents` as written), `speculate`, `advance` (seconds) and `run` (a request's keys) with `expect`: `[leading blocks, value]` | reproduce every `expect` |

**Keys.** `seed = blake2b-64("omnia.kv.v1" 0x1f model 0x1f str(block_tokens))`; the key of block `i`
is `blake2b-64(key_(i-1) as 8 big-endian bytes ++ its token ids as uint32 little-endian)`, the
first block's parent being the seed; full blocks only, at most 2048; a token id outside
`[0, 2^32)` ends the chain. Keys are written as 16 lowercase hex digits.

**Render.** A chat (`…/chat/completions`) is asked as its `messages`, with `add_generation_prompt`
(true unless the request says) and `add_special_tokens` (false unless it says), and the fields
its template reads when given (`tools`, `continue_final_message`, `chat_template`,
`chat_template_kwargs`, `documents`); a completion as its `prompt` string with
`add_special_tokens` (true unless it says). A message with a part that is not text, a list of
prompts, another route or a body that is not a JSON object asks nothing. `model` is the id the
engine serves it under.

**Streams.** A batch with `reset` drops what was held of the run first, and only then is the run
read at all; a stored block is held in its medium (unspecified reads as the GPU), a removal takes
one medium, `cleared` drops everything. A request's value is its leading run of blocks held,
each weighed by its fastest medium (GPU 1, CPU 0.5, disk 0.25), a speculative block (unexpired,
10 s) as the GPU.

Python's runs: `tests/contracts/test_kv_*.py`. The golden files are regenerated with
`OMNIA_INFER_UPDATE_GOLDEN=1`; their diff is a change of the wire.
