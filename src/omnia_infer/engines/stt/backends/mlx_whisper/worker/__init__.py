"""Whisper on Apple silicon's GPU, inside its environment: ``recogniser.py``
(MlxWhisperRecogniser)."""

from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxWhisperRecogniser

__all__ = ["MlxWhisperRecogniser"]
