"""``wav2vec2_onnx``: phonemes on a CPU (1.2, D46), and candidates scored by their phonemes (1.4,
D49).

    backend.py    Wav2Vec2PhonemeRecogniser
    alignment.py  CtcAlignment: a phoneme sequence's CTC log-likelihood over a clip's frames;
                  PhonemeTokens: G2P phonemes as the model's vocabulary ids
"""

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.alignment import (
    CtcAlignment,
    PhonemeTokens,
)
from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.recogniser import (
    Wav2Vec2PhonemeRecogniser,
)

__all__ = ["CtcAlignment", "PhonemeTokens", "Wav2Vec2PhonemeRecogniser"]
