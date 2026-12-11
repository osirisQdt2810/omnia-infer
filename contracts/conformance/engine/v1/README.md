# Conformance vectors: engine gauges and KV events

What an agent must read from an engine's own load figures and KV events (docs/architecture.md
D12, D16 and D25).

## Gauges

Each `gauges/*.json` holds `gauges` (an `EngineGauges`, as the agent protocol writes it), `body`
(what the engine's gauge path answered, as text) and `expected` (the `EngineLoad` it reads as,
as the agent protocol writes it).

- `prometheus`: each figure is read under the first of its names that the body holds; running
  and waiting are summed over their series, KV usage is the largest; a sample that is not a
  finite number is skipped; label values may hold spaces, braces and escaped quotes, and a
  timestamp may follow the value.
- `slots`: llama.cpp's slot list; running is the slots processing, and it says nothing else.
- What cannot be read (an empty body, another shape, an unknown format) is unknown: absent,
  never 0.

## KV events

`kv_events/<engine>-<version>/*.jsonl` is one stream an engine published: the first line names
the run (`replica_id`, `generation`, `model`), the `format` and the `topic`; each next line is one
ZeroMQ message as the engine sent it (`seq`, its 8-byte big-endian sequence number, and
`payload_hex`) and `expect`, the `omnia.kv.v1` `ReplicaKvEvents` an agent relays for it (as
`kv.v1` writes it), or null for none.

- vLLM 0.16 (`vllm`): a batch is MessagePack `[ts, events, data_parallel_rank?]`, each event a
  tagged array (`["BlockStored", block_hashes, parent_block_hash, token_ids, block_size,
  lora_id, medium, lora_name]`, `["BlockRemoved", block_hashes, medium]`,
  `["AllBlocksCleared"]`); a hash is bytes or an int; trailing fields may be absent.
- Every stored block is keyed by omnia's chained block key over its tokens
  (`../../../omnia/kv/v1/kv.proto`); a block whose parent hash was never seen, a LoRA block and
  a partial block are not keyed but counted in `dropped`; a removal of a hash never keyed is
  ignored.
- The stream's first message carries `reset`, and so does the first after a sequence gap or
  after a payload that could not be read (which relays nothing).
- `vllm-0.16.0/live_capture.jsonl` was recorded from a real vLLM 0.16.0; the others are
  synthetic, one rule each.

Python's runs: `tests/contracts/test_engine_gauges.py`, `tests/contracts/test_engine_kv_events.py`.
