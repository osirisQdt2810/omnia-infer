"""What every other box stands on. Imports only itself and ``client``, and never fastapi or
uvicorn.

    registry.py        Registry[T]: the one name -> class mechanism (engines, device probes)
    errors.py          ConfigError; InferFailure (the error-model base) and its generic refusals
    file_names.py      FileNames: a text told without the folders of this machine's files
    multipart_form.py  MultipartForm, FormError: the one body format the workers share
    home/              the home folder: where it is, its layout, its lock, its config.toml tables
    process/           child processes: trees, loopback ports, library paths, output
    telemetry/         metrics (Prometheus text, merged across processes), the request id, the
                       gateway's log lines
    kv_keys/           the KV block keys, prefix index and engine-hash map behind KvKeys: in Python
                       (the oracle) or the omnia-infer-kv Rust wheel (D43)
    failures.py        What a caller is told when a model cannot answer: not installed, still
                       loading, no free card.
    contracts/         What the boxes say to each other, one folder per conversation.
    devices/           Which hardware is here, and whether it is free.

This file imports nothing: it is copied into every engine environment (``WorkerPackage``).
"""
