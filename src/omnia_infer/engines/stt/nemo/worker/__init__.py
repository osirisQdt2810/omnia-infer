"""NeMo on a CUDA GPU: the ``nemo`` recogniser (1.5, D50) and its live decoder.

    backend.py   NemoRecogniser: a ``.nemo`` archive, whole files at full context
    streamer.py  NemoCacheAwareStreamer: cache-aware live decoding
"""

from omnia_infer.engines.stt.nemo.worker.backend import NemoRecogniser
from omnia_infer.engines.stt.nemo.worker.streamer import NemoCacheAwareStreamer

__all__ = ["NemoCacheAwareStreamer", "NemoRecogniser"]
