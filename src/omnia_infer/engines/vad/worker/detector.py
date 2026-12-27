"""What a voice-activity detector is: one ``VoiceDetector`` subclass per model or native
implementation, and the registry ``--detector`` picks from (1.7, D52).

    VoiceDetector    the ABC: ``load`` once, then ``listen`` for each stream's own state
    DetectorState    the ABC of one listen: ``probability`` of each window it is fed, in order
    DETECTORS, register_detector
                     ``--detector`` name -> VoiceDetector subclass
    detector_for     ``--detector`` (``OMNIA_INFER_VAD_DETECTOR``) -> the detector to run

A detector reads fixed windows of mono float audio at its own rate, and remembers what came
before (a word's start is judged by the silence before it), so every listen has a state of its
own over one loaded model.

The worker's venv holds no ``omnia_infer.core.registry``, so the registry is a plain mapping
with a decorator, as the speech and text-recognition workers' are.
"""

from __future__ import annotations

import abc
import importlib
from pathlib import Path
from typing import Any, Callable, ClassVar, TypeVar

#: ``--detector``'s default: the first registered detector this machine can run.
AUTO = "auto"


class DetectorState(abc.ABC):
    """One listen's state over a loaded detector."""

    @abc.abstractmethod
    def probability(self, window: Any) -> float:
        """How likely ``window`` (the detector's ``window_samples`` float32 samples, -1 to 1)
        is speech, 0 to 1, after every window before it."""


class VoiceDetector(abc.ABC):
    """One way of telling speech from any other sound, in one worker."""

    #: Its registry name (``register_detector`` sets it).
    name: ClassVar[str] = ""
    #: The rate it reads, in Hz, and the samples one probability covers.
    sample_rate: ClassVar[int] = 16000
    window_samples: ClassVar[int] = 512

    def __init__(self, model_dir: Path) -> None:
        #: The model's weights folder.
        self.model_dir = model_dir

    @classmethod
    def available(cls) -> bool:
        """Whether this machine can run it (its platform is this one)."""
        return True

    @property
    @abc.abstractmethod
    def loaded(self) -> bool:
        """Whether :meth:`load` has finished."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load the model, once, before the first listen (the worker's load thread)."""

    @abc.abstractmethod
    def listen(self) -> DetectorState:
        """A fresh state: a new recording, nothing heard yet."""

    @property
    def window_ms(self) -> float:
        """The audio one probability covers, in milliseconds."""
        return 1000.0 * self.window_samples / self.sample_rate


D = TypeVar("D", bound=type)

#: ``--detector`` name -> VoiceDetector subclass (each subpackage registers itself on import).
DETECTORS: dict[str, type[VoiceDetector]] = {}


def register_detector(name: str) -> Callable[[D], D]:
    def decorate(cls: D) -> D:
        cls.name = name
        DETECTORS[name] = cls
        return cls
    return decorate


def _find() -> None:
    """Every detector, registered: found by its engine's folder."""
    for worker in sorted(Path(__file__).parents[1].glob("*/worker/__init__.py")):
        importlib.import_module(f"omnia_infer.engines.vad.{worker.parents[1].name}.worker")


def choices() -> tuple[str, ...]:
    """What ``--detector`` may pick."""
    _find()
    return (AUTO, *sorted(DETECTORS))


def detector_for(choice: str, model_dir: Path) -> VoiceDetector:
    """The detector ``choice`` names (:data:`AUTO`: the first this machine can run).

    Raises:
        ValueError: it names none, or none runs here.
    """
    _find()
    if choice != AUTO:
        if choice not in DETECTORS:
            raise ValueError(f"no voice detector {choice!r}; known: {', '.join(choices())}")
        return DETECTORS[choice](model_dir)
    for cls in DETECTORS.values():
        if cls.available():
            return cls(model_dir)
    raise ValueError("no voice detector runs on this machine")
