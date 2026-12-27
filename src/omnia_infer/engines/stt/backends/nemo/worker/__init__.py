"""NeMo on a CUDA GPU, inside its environment (1.5, D50).

    recogniser.py  Runs such a model on a whole recording.
    streamer.py    NemoCacheAwareStreamer: cache-aware live decoding
"""

from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser

__all__ = ["NemoRecogniser"]
