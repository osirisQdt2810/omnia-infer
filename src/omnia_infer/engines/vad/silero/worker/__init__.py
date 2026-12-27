"""``silero``: Silero VAD on ONNX Runtime, every platform's CPU.

    backend.py  SileroDetector, SileroState
"""

from omnia_infer.engines.vad.silero.worker.backend import SileroDetector, SileroState

__all__ = ["SileroDetector", "SileroState"]
