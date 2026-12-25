"""ENGINE-SIDE: the engines' own server processes, each run inside its engine's own venv and
started by package path (``python -m omnia_infer.workers.<kind>``) from an engine's command.

The import rule (checked by ``tests/architecture/``): from ``omnia_infer`` a worker imports only
``omnia_infer.workers.*``, ``omnia_infer.core.multipart_form`` and ``omnia_infer.client``,
anywhere in the file; otherwise only the stdlib and its own engine's packages — never the
gateway, fastapi, uvicorn or httpx. An engine env holds a copy of exactly that much
(``WorkerPackage``), so a worker that reached further would fail there.

    server.py        WorkerServer, WorkerApp, Activity, RequestError, WorkerArgs, retitle()
    pinned_files.py  PinnedFiles, AssetError: verify one asset by size and SHA-256
    stt/             faster-whisper; mlx-whisper on Apple silicon (``/v1/audio/transcriptions``)
    tts/             Kokoro, Piper, VietTTS (``/v1/audio/speech``)
    embeddings/      sentence-transformers on ONNX (``/v1/embeddings``)
    image/           diffusers (``/v1/images/generations``)
    ocr/             PP-OCRv6 on ONNX Runtime; Apple's Vision on macOS (``/v1/ocr``)
    vad/             Silero VAD on ONNX Runtime (``/v1/audio/activity``)

This file imports nothing.
"""
