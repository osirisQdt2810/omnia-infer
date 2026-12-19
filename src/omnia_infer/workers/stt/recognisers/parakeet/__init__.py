"""Parakeet TDT on Apple silicon's GPU: the ``parakeet_mlx`` recogniser (1.2, D45), and its
live decoder (1.5, D50).

    backend.py   ParakeetMlxRecogniser
    streamer.py  ParakeetMlxStreamer: cache-aware live decoding
"""

from omnia_infer.workers.stt.recognisers.parakeet.backend import ParakeetMlxRecogniser
from omnia_infer.workers.stt.recognisers.parakeet.streamer import ParakeetMlxStreamer

__all__ = ["ParakeetMlxRecogniser", "ParakeetMlxStreamer"]
