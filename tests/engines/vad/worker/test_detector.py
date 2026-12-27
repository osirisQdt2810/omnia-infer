"""The detectors' registry: ``--detector`` names one, ``auto`` takes the first that runs here."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.vad.silero.worker.backend import SileroDetector
from omnia_infer.engines.vad.worker import detectors
from omnia_infer.engines.vad.worker.detector import VoiceDetector, detector_for


def test_silero_is_registered_and_what_auto_takes():
    assert detectors.choices() == ("auto", "silero")
    assert isinstance(detector_for("auto", Path(".")), SileroDetector)
    assert isinstance(detector_for("silero", Path(".")), SileroDetector)
    assert detector_for("auto", Path(".")).window_ms == 32.0


def test_auto_passes_over_one_this_machine_cannot_run(monkeypatch):
    class Elsewhere(SileroDetector):
        @classmethod
        def available(cls) -> bool:
            return False

    known: dict[str, type[VoiceDetector]] = {"native": Elsewhere, "silero": SileroDetector}
    monkeypatch.setattr(detectors.base, "DETECTORS", known)
    assert type(detector_for("auto", Path("."))) is SileroDetector
    known.pop("silero")
    with pytest.raises(ValueError, match="no voice detector runs"):
        detector_for("auto", Path("."))
    with pytest.raises(ValueError, match="known: auto, native"):
        detector_for("other", Path("."))
