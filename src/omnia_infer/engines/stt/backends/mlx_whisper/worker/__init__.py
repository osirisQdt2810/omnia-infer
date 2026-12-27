"""Whisper on Apple silicon's GPU, inside its environment: ``recogniser.py`` (MlxRecogniser)."""

from omnia_infer.engines.stt.backends.mlx_whisper.worker.recogniser import MlxRecogniser

__all__ = ["MlxRecogniser"]
