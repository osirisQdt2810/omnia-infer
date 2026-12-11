# Conformance vectors: engine gauges

What an agent must read from an engine's own load figures (docs/architecture.md D12 and D16).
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

Python's run: `tests/contracts/test_engine_gauges.py`.
