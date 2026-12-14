"""Layer 0: the infrastructure every higher layer shares. Imports nothing in ``omnia_infer``
outside ``core`` (strict), and never fastapi, uvicorn or httpx.

    registry.py        Registry[T]: the one name -> class mechanism (engines, device probes)
    errors.py          ConfigError; InferFailure (the error-model base) and its generic refusals
    multipart_form.py  MultipartForm, FormError: the one body format the workers share
    wire.py            ProtoJson, WireSchema, WireError: dataclasses as proto3 JSON (D10), the
                       wire of every contract between processes (agent.v1, routing.v1)
    envelope.py        Envelope, EnvelopeError: one frame of a message stream (gateway.v1's)
    home/              the home folder: where it is, its layout, its lock, its config.toml tables
    process/           child processes: trees, loopback ports, library paths, output
    telemetry/         metrics (Prometheus text, merged across processes), the request id, the
                       gateway's log lines
    kv_keys/           the KV block keys, prefix index and engine-hash map behind KvKeys: in
                       Python (the oracle) or the omnia-infer-kv Rust wheel (D43)
    deps/              the dependency manifest (D39): read, checked, rendered into the pins
                       modules, and what bumping a pin touches (a repository tool)

This file imports nothing: it is copied into every engine environment (``WorkerPackage``).
"""
