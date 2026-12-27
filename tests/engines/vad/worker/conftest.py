"""A fake detector for the voice-activity worker's tests (no ONNX Runtime needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.vad.worker.detector import DetectorState, VoiceDetector


class FakeState(DetectorState):
    """Speech is any window whose loudest sample passes a tenth of full scale; counts its
    windows, so a test sees one listen's state is not another's."""

    def __init__(self) -> None:
        self.windows = 0

    def probability(self, window) -> float:
        self.windows += 1
        assert len(window) == FakeDetector.window_samples
        return 1.0 if abs(window).max() > 0.1 else 0.0


class FakeDetector(VoiceDetector):
    name = "fake"

    def __init__(self) -> None:
        super().__init__("fake", Path("."))
        self.done = False
        self.states: list[FakeState] = []

    @property
    def loaded(self) -> bool:
        return self.done

    def load(self) -> None:
        self.done = True

    def listen(self) -> FakeState:
        self.states.append(FakeState())
        return self.states[-1]


@pytest.fixture
def detector() -> FakeDetector:
    fake = FakeDetector()
    fake.load()
    return fake
