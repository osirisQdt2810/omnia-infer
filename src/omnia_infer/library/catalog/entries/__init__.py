"""Data only: tuples of :class:`~omnia_infer.library.catalog.models.ModelSpec`, one module
per kind; read by ``ModelCatalog`` through a deferred import.

    weights.py  WEIGHTS: every variant's pinned files, generated from ``deploy/deps/manifest.toml``
                (D39)
    audio/      Models that hear or speak.
    language/   Models that write or compare text.
    vision/     Models that draw, or read a page.
"""

from omnia_infer.library.catalog.entries.audio.stt import SPEECH_MODELS
from omnia_infer.library.catalog.entries.audio.tts import TTS_MODELS
from omnia_infer.library.catalog.entries.audio.vad import VAD_MODELS
from omnia_infer.library.catalog.entries.language.embeddings import EMBEDDING_MODELS
from omnia_infer.library.catalog.entries.language.text import TEXT_MODELS
from omnia_infer.library.catalog.entries.vision.image import IMAGE_MODELS
from omnia_infer.library.catalog.entries.vision.ocr import OCR_MODELS

__all__ = ["EMBEDDING_MODELS", "IMAGE_MODELS", "OCR_MODELS", "SPEECH_MODELS", "TEXT_MODELS",
           "TTS_MODELS", "VAD_MODELS"]
