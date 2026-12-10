"""Layer 0: the infrastructure every higher layer shares. Imports nothing in ``omnia_infer``
outside ``core`` (strict), and never fastapi, uvicorn or httpx.

    registry.py        Registry[T]: the one name -> class mechanism (engines, device probes)
    errors.py          ConfigError; InferFailure (the error-model base) and its generic refusals
    multipart_form.py  MultipartForm, FormError: the one body format the workers share
    wire.py            ProtoJson, WireSchema, WireError: dataclasses as proto3 JSON (D10), the
                       wire of every contract between processes (agent.v1, routing.v1)
    home/              the home folder: where it is, its layout, its lock, its config.toml tables
    process/           child processes: trees, loopback ports, library paths, output
    telemetry/         metrics (Prometheus text), the request id, the gateway's log lines

This file imports nothing: it is copied into every engine environment (``WorkerPackage``).
"""
