"""Data only: tuples of :class:`~omnia_infer.library.catalog.models.ModelSpec`, one module
per kind; read by ``ModelCatalog`` through a deferred import.

    text.py        TEXT_MODELS: GGUF via llama.cpp (and vLLM's AWQ variant, D6)
    stt.py         SPEECH_MODELS: Whisper for faster-whisper (and MLX's variant on Apple
                   silicon's GPU, 0.20); VAD_MODELS: Silero VAD (where a recording is
                   speech, 1.7)
    tts.py         TTS_MODELS: piper voices, kokoro-82m, viet-tts
    embeddings.py  EMBEDDING_MODELS: all-MiniLM-L6-v2
    image.py       IMAGE_MODELS: SDXL-Turbo
    ocr.py         OCR_MODELS: PP-OCRv6 small (text read off a page, 1.6)
    weights.py     WEIGHTS: every variant's pinned files, generated from
                   ``deploy/deps/manifest.toml`` (D39)
"""

from omnia_infer.library.catalog.entries.audio.stt import SPEECH_MODELS, VAD_MODELS
from omnia_infer.library.catalog.entries.audio.tts import TTS_MODELS
from omnia_infer.library.catalog.entries.language.embeddings import EMBEDDING_MODELS
from omnia_infer.library.catalog.entries.language.text import TEXT_MODELS
from omnia_infer.library.catalog.entries.vision.image import IMAGE_MODELS
from omnia_infer.library.catalog.entries.vision.ocr import OCR_MODELS

__all__ = ["EMBEDDING_MODELS", "IMAGE_MODELS", "OCR_MODELS", "SPEECH_MODELS", "TEXT_MODELS",
           "TTS_MODELS", "VAD_MODELS"]
