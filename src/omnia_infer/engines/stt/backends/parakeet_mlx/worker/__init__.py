"""Parakeet TDT on Apple silicon's GPU, inside its environment (1.2, D45).

    recogniser.py  Runs Parakeet on a whole recording.
    streamer.py    ParakeetMlxStreamer: cache-aware live decoding (1.5, D50)
"""

from omnia_infer.engines.stt.backends.parakeet_mlx.worker.recogniser import ParakeetMlxRecogniser

__all__ = ["ParakeetMlxRecogniser"]
