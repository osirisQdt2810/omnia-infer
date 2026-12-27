"""Parakeet TDT on Apple silicon's GPU: the ``parakeet_mlx`` recogniser (1.2, D45), and its
live decoder (1.5, D50).

    streamer.py    ParakeetMlxStreamer: cache-aware live decoding
    recogniser.py  Runs Parakeet on a whole recording.
"""

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import ParakeetMlxRecogniser
from omnia_infer.engines.stt.backends.parakeet_mlx.worker.streamer import ParakeetMlxStreamer

__all__ = ["ParakeetMlxRecogniser", "ParakeetMlxStreamer"]
