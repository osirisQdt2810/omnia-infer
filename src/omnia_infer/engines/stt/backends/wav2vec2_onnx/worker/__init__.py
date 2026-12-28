"""A wav2vec2 model of sounds inside its environment (1.2, D46).

    recogniser.py  Turns a recording into the sounds that were spoken.
    sounds.py      What such a model says in a reply that a model of words does not
    alignment.py   CtcAlignment, PhonemeTokens: how well a sequence of sounds fits a clip (1.4, D49)
    phonemes/      The sounds a text should have: Phonemizer, and which one speaks here
"""

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.recogniser import (
    Wav2Vec2PhonemeRecogniser,
)

__all__ = ["Wav2Vec2PhonemeRecogniser"]
