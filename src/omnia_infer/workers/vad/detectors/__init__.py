"""The voice-activity detectors: the VoiceDetector ABC and one subpackage per detector, which
the worker's ``--detector`` picks (1.7, D52).

    base.py    VoiceDetector, DetectorState (the ABCs), DETECTORS, register_detector,
               choices, detector_for
    silero/    SileroDetector: ``silero``, Silero VAD on ONNX Runtime, any platform's CPU

Importing the package registers every detector; each imports its runtime's packages inside its
methods only, so any platform's env imports all of them.
"""

from omnia_infer.workers.vad.detectors.base import (
    AUTO,
    DETECTORS,
    DetectorState,
    VoiceDetector,
    choices,
    detector_for,
    register_detector,
)
from omnia_infer.workers.vad.detectors.silero import SileroDetector

__all__ = ["AUTO", "DETECTORS", "DetectorState", "SileroDetector", "VoiceDetector", "choices",
           "detector_for", "register_detector"]
