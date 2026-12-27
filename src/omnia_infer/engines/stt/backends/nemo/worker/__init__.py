"""NeMo on a CUDA GPU: the ``nemo`` recogniser (1.5, D50) and its live decoder.

    streamer.py    NemoCacheAwareStreamer: cache-aware live decoding
    recogniser.py  Runs such a model on a whole recording.
"""

from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser
from omnia_infer.engines.stt.backends.nemo.worker.streamer import NemoCacheAwareStreamer

__all__ = ["NemoCacheAwareStreamer", "NemoRecogniser"]
