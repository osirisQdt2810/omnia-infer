"""The TTS workers: piper, kokoro, viet-tts — each a synthesizer behind one common front, run by
``python -m omnia_infer.engines.tts.worker --engine piper|kokoro|viet_tts``.

    __main__.py       the process entry point: ``app.main()``
    app.py            TtsApp, Synthesizer, main(): the ``POST /v1/audio/speech`` front
    encoder.py        AudioEncoder: PCM -> wav/mp3/opus/flac (``wave`` always; ``av`` lazily)
    synthesizers.py   KokoroWorker, PiperWorker, VietTtsWorker, RequestError, EspeakDataPath
    pins.py           Kokoro's pin tables (data, generated from deploy/deps/manifest.toml)
"""

from omnia_infer.engines.tts.worker.app import Synthesizer, TtsApp, main
from omnia_infer.engines.tts.worker.encoder import AudioEncoder
from omnia_infer.engines.tts.worker.synthesizers import (
    EspeakDataPath,
    KokoroWorker,
    PiperWorker,
    RequestError,
    VietTtsWorker,
)

__all__ = ["AudioEncoder", "EspeakDataPath", "KokoroWorker", "PiperWorker", "RequestError",
           "Synthesizer", "TtsApp", "VietTtsWorker", "main"]
