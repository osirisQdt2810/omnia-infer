"""``mlx_whisper``: Whisper on Apple silicon's GPU (0.20).

    backend.py  MlxRecogniser
"""

from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxRecogniser

__all__ = ["MlxRecogniser"]
