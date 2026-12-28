"""espeak-ng through ctypes: the lv-60 recogniser's alphabet (D46).

    phonemizer.py  espeak-ng through ctypes: the reference phonemes in the alphabet the lv-60
                   recogniser was trained on (D46).
"""

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.espeak.phonemizer import (
    EspeakPhonemizer,
)

__all__ = ["EspeakPhonemizer"]
