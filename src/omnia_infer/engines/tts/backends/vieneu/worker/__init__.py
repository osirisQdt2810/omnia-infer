"""The code that runs in this engine's own environment.

    synthesizer.py  Speaks a text with one of the preset voices.
    pace.py         The same speech, slower or faster.
"""

from omnia_infer.engines.tts.backends.vieneu.worker.synthesizer import VieneuSynthesizer

__all__ = ["VieneuSynthesizer"]
