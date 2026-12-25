"""``silero``: Silero VAD on ONNX Runtime, every platform's CPU.

    backend.py  SileroDetector, SileroState
"""

from omnia_infer.workers.vad.detectors.silero.backend import SileroDetector, SileroState

__all__ = ["SileroDetector", "SileroState"]
