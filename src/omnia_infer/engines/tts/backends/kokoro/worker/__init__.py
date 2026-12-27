"""Kokoro inside its environment.

    pins.py         The exact voice files, written by a tool.
    synthesizer.py  Speaks with Kokoro.
"""

from omnia_infer.engines.tts.backends.kokoro.worker.synthesizer import KokoroSynthesizer

__all__ = ["KokoroSynthesizer"]
